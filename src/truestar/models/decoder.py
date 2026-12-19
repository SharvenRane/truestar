"""The native decoder: one ``truestar.nn`` layer family that covers Llama 3, Mistral, Qwen2, Qwen3,
Phi 3, Gemma 2, Gemma 3 (text) and the mixture of experts families Mixtral, Qwen2 MoE, Qwen3 MoE,
OLMoE and DeepSeek V3 (multi head latent attention), configured from ``DecoderConfig``.

Every ``forward`` is in the native subset (docs/NN.md), so the model runs eagerly through PyTorch
and compiles as a native function from this source: no torch.export, no PyTorch exporter.

The parameter tree uses the Hugging Face module names (``l0.self_attn.q_proj.w``,
``l0.mlp.experts.3.down_proj.w``), so a LoRA target pattern written for a Hugging Face model
(``q_proj``, ``v_proj``) selects the same layers here (docs/LORA.md).

Precision follows transformers: the RMSNorm, the rotary angles, a capped attention's softmax and
the router's softmax or sigmoid are computed in ``upcast`` (float32 for float32 and narrower
models, float64 for a float64 model) and cast back, as the Hugging Face modules do with
``.float()``.

Routed experts use the static form of ``truestar.moe.static_experts`` (every expert on every
token, the routed ones kept by a mask, summed in expert order as transformers' ``index_add_``
loop does), and the router's choice is the first k of a stable descending sort, which is
``truestar.moe.TIE_RULE`` (larger score first, equal scores to the lower expert index) in eager
PyTorch and in the compiled program alike.
"""

from __future__ import annotations

from typing import Tuple

from ..frontend import ops
from ..nn.core import Layer, Param, fan_in_uniform, layer, ones, zeros
from ..nn.layers import Embedding, Linear


@layer
class QuantizedLinear(Layer):
    """A linear layer whose weight stays quantized: the leaves ``qdata``, ``qscale`` and, as the
    format needs, ``qzero`` and ``qperm`` (layout in ``truestar.quant.native``), plus ``b``. Its
    call is the IR op ``quant_linear`` (docs/QUANT.md): exact float64 dequantization in the
    reference, the quantized kernel on CUDA, checked against float64 on its first call.
    ``quant`` is the format with an optional ``+perm`` (GPTQ act order), for example
    ``"int4:g128:zp+perm"``."""

    d_in: int
    d_out: int
    quant: str
    bias: bool = False
    dtype: str = "f32"

    def params(self):
        """The parameter specs of the quantized layer (packed weight, scales, zero points, permutation, bias)."""
        from ..quant import native as QN
        spec, perm = QN.split_spec(self.quant)
        out = {k: Param(shp, zeros, dt) for k, (shp, dt) in
               QN.param_layout(spec, self.d_out, self.d_in, perm).items()}
        if self.bias:
            out["b"] = Param((self.d_out,), zeros)
        return out

    @property
    def spec_name(self) -> str:
        """The quantization spec without the ``+perm`` suffix."""
        return self.quant.partition("+")[0]

    @property
    def zp(self) -> bool:
        """True when the spec has a ``qzero`` leaf: zero points, or the NVFP4 tensor scale."""
        spec = self.quant.partition("+")[0]
        return spec.endswith(":zp") or spec.startswith("affine") or spec == "nvfp4"

    @property
    def perm(self) -> bool:
        """True when the weight carries an input permutation (act order)."""
        return self.quant.endswith("+perm")

    def forward(self, p, x):
        """The layer on its quantized parameters.

        Args:
            p: the parameters.
            x: the input.

        Returns:
            The output.
        """
        z = None
        q = None
        b = None
        if self.zp:
            z = p["qzero"]
        if self.perm:
            q = p["qperm"]
        if self.bias:
            b = p["b"]
        return ops.quant_linear(x, p["qdata"], p["qscale"], z, q, b, spec=self.spec_name)


def _lin(d_in: int, d_out: int, bias: bool, dtype: str, quant: str = "", segs: int = 1):
    """A plain Linear, a QuantizedLinear when the model was loaded from a quantized folder, or a
    TreeLinear when the row parallel contraction is split into ``segs`` fixed segments."""
    if quant:
        return QuantizedLinear(d_in, d_out, quant, bias, dtype)
    if segs > 1:
        return TreeLinear(d_in, d_out, bias, dtype, segs)
    return Linear(d_in, d_out, bias, dtype)


@layer
class TreeLinear(Layer):
    """``x W^T + b`` with the input features cut into ``segs`` (2 or 4) equal contiguous segments, each
    contracted on its own and the segment results added as a balanced tree, ``(s0 + s1) + (s2 + s3)``,
    then the bias. The parameters are a Linear's (``w`` [d_out, d_in], ``b``). A tensor parallel rank
    that holds a contiguous half (quarter) of the input features computes the subtree ``s0 + s1``
    (``s0``) of the same tree, so TP 2 and TP 4 finish the very sum of one device
    (truestar.onpolicy.tp).

    Args:
        d_in: input features, an int divisible by segs.
        d_out: output features, an int.
        bias: has a bias, default False.
        dtype: parameter dtype name, default "f32".
        segs: 2 or 4, default 4.
    """

    d_in: int
    d_out: int
    bias: bool = False
    dtype: str = "f32"
    segs: int = 4

    def params(self):
        """The parameter spec: ``{"w": [d_out, d_in]}`` and ``"b"`` [d_out] with ``bias``."""
        out = {"w": Param((self.d_out, self.d_in), fan_in_uniform(self.d_in))}
        if self.bias:
            out["b"] = Param((self.d_out,), zeros)
        return out

    def forward(self, p, x):
        """The segment tree contraction.

        Args:
            p: ``{"w", "b"}``.
            x: tensor [..., d_in].
        Returns:
            tensor [..., d_out].
        """
        k = self.d_in // self.segs
        w = p["w"]
        s0 = ops.linear(x[..., 0:k], w[:, 0:k])
        s1 = ops.linear(x[..., k:2 * k], w[:, k:2 * k])
        if self.segs == 2:
            y = s0 + s1
        else:
            s2 = ops.linear(x[..., 2 * k:3 * k], w[:, 2 * k:3 * k])
            s3 = ops.linear(x[..., 3 * k:4 * k], w[:, 3 * k:4 * k])
            y = (s0 + s1) + (s2 + s3)
        if self.bias:
            y = y + p["b"]
        return y


@layer
class DecoderNorm(Layer):
    """RMSNorm as transformers computes it. ``kind`` "llama": ``w * cast(norm(x))``; "gemma":
    ``cast(norm(x) * (1 + w))`` with the product in ``upcast``.

    Args:
        dim: size of the normalized last dim, an int.
        eps: epsilon added to the mean square, a float, default 1e-6.
        kind: "llama" (default) or "gemma".
        upcast: dtype name the norm and the gemma product run in, default "f32".
        dtype: parameter dtype name, default "f32".
    """

    dim: int
    eps: float = 1e-6
    kind: str = "llama"
    upcast: str = "f32"
    dtype: str = "f32"

    def params(self):
        """The parameter spec.

        Returns:
            dict {"w": Param of shape [dim]}, initialised to ones ("llama") or zeros ("gemma").
        """
        return {"w": Param((self.dim,), zeros if self.kind == "gemma" else ones)}

    def forward(self, p, x):
        """RMS normalize over the last dim.

        Args:
            p: the tree {"w": [dim]}.
            x: input [..., dim].
        Returns:
            tensor of x's shape and dtype; the statistics are computed in ``upcast``.
        """
        h = ops.cast(x, self.upcast)
        h = h * ops.rsqrt(ops.mean(h * h, dim=-1, keepdim=True) + self.eps)
        if self.kind == "gemma":
            return ops.cast(h * (ops.cast(p["w"], self.upcast) + 1.0), x.dtype)
        return p["w"] * ops.cast(h, x.dtype)


@layer
class RopeTable(Layer):
    """Rotary frequencies held as a float32 tree entry ``inv`` (the values transformers computes),
    and the cos and sin tables for positions: ``cos, sin = table(p, pos, like)``. ``pos`` int64 [T]
    gives tables [T, rot]; per row positions [B, T] give [B, 1, T, rot]. ``att`` (yarn, longrope)
    multiplies both in ``upcast`` before the cast, as transformers does.

    Args:
        half: half the rotated size (the number of frequencies), an int.
        upcast: dtype name the cos and sin tables are scaled in, default "f32".
        att: factor both tables are multiplied by (yarn, longrope), a float, default 1.0.
        dtype: parameter dtype name, default "f32".
    """

    half: int
    upcast: str = "f32"
    att: float = 1.0
    dtype: str = "f32"

    def params(self):
        """The parameter spec.

        Returns:
            dict {"inv": Param of shape [half]}, the inverse frequencies (zeros until loaded or drawn by init).
        """
        return {"inv": Param((self.half,), zeros)}

    def forward(self, p, pos, like, rows=False):
        """Cosine and sine tables for positions.

        Args:
            p: the tree {"inv": [half]}.
            pos: int64 positions, [T], or [B, T] with ``rows``.
            like: a tensor whose dtype the tables take.
            rows: True when ``pos`` holds per row positions.
        Returns:
            (cos, sin), each [T, 2 * half], or [B, 1, T, 2 * half] with ``rows``; ``att`` is multiplied in.
        """
        inv = ops.cast(p["inv"], self.upcast)
        if rows:
            B = pos.shape[0]
            T = pos.shape[1]
            ang = ops.reshape(ops.cast(pos, self.upcast), [B, T, 1]) * ops.reshape(inv, [1, 1, self.half])
        else:
            ang = ops.reshape(ops.cast(pos, self.upcast), [pos.shape[0], 1]) * ops.reshape(inv, [1, self.half])
        ang = ops.cat([ang, ang], dim=-1)
        c = ops.cos(ang)
        s = ops.sin(ang)
        if self.att != 1.0:
            c = c * self.att
            s = s * self.att
        c = ops.cast(c, like.dtype)
        s = ops.cast(s, like.dtype)
        if rows:
            c = ops.reshape(c, [pos.shape[0], 1, pos.shape[1], 2 * self.half])
            s = ops.reshape(s, [pos.shape[0], 1, pos.shape[1], 2 * self.half])
        return c, s


@layer
class RotateHalf(Layer):
    """x cos + rotate_half(x) sin over the first ``rot`` features of x [..., T, D] (the rest pass).
    ``interleave``: the rotated features are stored in pairs (x0, x1), (x2, x3), ... (DeepSeek);
    they are first laid out as (evens, odds), which is what transformers' interleaved rotation
    returns.

    Args:
        rot: number of leading features that are rotated, an int.
        head_dim: size of the last dim of x, an int.
        interleave: the rotated features are stored in pairs (DeepSeek), default False.
    """

    rot: int
    head_dim: int
    interleave: bool = False

    def forward(self, x, cos, sin):
        """Rotate the first ``rot`` features of x by the angles of cos and sin.

        Args:
            x: tensor [B, H, T, D].
            cos: cosines from ``RopeTable``.
            sin: sines from ``RopeTable``.
        Returns:
            tensor [B, H, T, D]; features beyond ``rot`` pass unchanged.
        """
        h = self.rot // 2
        if self.interleave:
            B = x.shape[0]
            H = x.shape[1]
            T = x.shape[2]
            x = ops.reshape(ops.permute(ops.reshape(x, [B, H, T, h, 2]), [0, 1, 2, 4, 3]), [B, H, T, self.rot])
        if self.rot == self.head_dim:
            r = ops.cat([-x[..., h:], x[..., :h]], dim=-1)
            return x * cos + r * sin
        xr = x[..., :self.rot]
        r = ops.cat([-xr[..., h:], xr[..., :h]], dim=-1)
        return ops.cat([xr * cos + r * sin, x[..., self.rot:]], dim=-1)


@layer
class ScoreAttention(Layer):
    """softmax(scale q k^T, masked) v with grouped key/value heads; with ``softcap`` > 0 the scores
    are capped ``cap tanh(s / cap)`` and the softmax runs in ``upcast`` (Gemma 2).

    Args:
        heads: number of query heads, an int.
        kv_heads: number of key value heads, an int that divides heads.
        scale: multiplier of the scores, a float.
        softcap: score cap, a float, default 0.0 (no cap).
        upcast: dtype name the softmax runs in when softcap > 0, default "f32".
    """

    heads: int
    kv_heads: int
    scale: float
    softcap: float = 0.0
    upcast: str = "f32"

    def forward(self, q, k, v, keep):
        """softmax(scale q k^T, masked) v with grouped key value heads.

        Args:
            q: queries [B, heads, T, D].
            k: keys [B, kv_heads, S, D].
            v: values [B, kv_heads, S, Dv].
            keep: bool mask, True where a query may attend to a key slot.
        Returns:
            tensor [B, heads, T, Dv].
        """
        if self.softcap > 0.0:
            g = self.heads // self.kv_heads
            kk = k
            vv = v
            if g > 1:
                kk = ops.repeat_interleave(k, g, 1)
                vv = ops.repeat_interleave(v, g, 1)
            s = ops.matmul(q, ops.transpose(kk, 2, 3)) * self.scale
            s = ops.tanh(s / self.softcap) * self.softcap
            s = ops.where(keep, s, ops.full_like(s, float("-inf")))
            w = ops.cast(ops.softmax(ops.cast(s, self.upcast), dim=-1), q.dtype)
            return ops.matmul(w, vv)
        return ops.attention(q, k, v, mask=keep, scale=self.scale, enable_gqa=self.kv_heads != self.heads)


@layer
class DecoderAttention(Layer):
    """Grouped query self attention with rotary positions, optional q and k norms (per head, or
    over the whole projection with ``qk_norm_full``), ``clip_qkv``, a sliding window (in the mask)
    and score capping (``softcap`` > 0).

    Args:
        dim: model width, an int.
        heads: number of query heads, an int.
        kv_heads: number of key value heads, an int.
        head_dim: size of one head, an int.
        rot: rotated part of each head, an int.
        scale: attention score scale, a float.
        qkv_bias: q, k and v projections have biases, default False.
        o_bias: the output projection has a bias, default False.
        qk_norm: normalize q and k, default False.
        norm_kind: "llama" (default) or "gemma" for those norms.
        eps: norm epsilon, a float, default 1e-6.
        softcap: score cap, a float, default 0.0 (no cap).
        qk_norm_full: norm over the whole projection instead of per head, default False.
        clip_qkv: clamp q, k and v to [-c, c], a float, default 0.0 (off).
        upcast: dtype name of the softmax and norm math, default "f32".
        dtype: parameter dtype name, default "f32".
        quant: format of a quantized folder, a str, default "" (plain linears).
        segs: 1 (default), 2 or 4: o_proj as a ``TreeLinear`` segment tree.
        anchor_row: False (default); True means ``keep`` carries one leading anchor query row (see DecoderLM
            ``pad_attend_valid``) that is attended for and dropped.
    """

    dim: int
    heads: int
    kv_heads: int
    head_dim: int
    rot: int
    scale: float
    qkv_bias: bool = False
    o_bias: bool = False
    qk_norm: bool = False
    norm_kind: str = "llama"
    eps: float = 1e-6
    softcap: float = 0.0
    qk_norm_full: bool = False
    clip_qkv: float = 0.0
    upcast: str = "f32"
    dtype: str = "f32"
    quant: str = ""               # a quantized folder's format: q, k, v, o are QuantizedLinear
    segs: int = 1                 # > 1: o_proj is a TreeLinear (tensor parallel invariant rows)
    anchor_row: bool = False      # keep has one leading anchor query row (truestar.onpolicy, DecoderLM pad_attend_valid)

    def children(self):
        """The child layers, under Hugging Face names.

        Returns:
            dict: "q_proj", "k_proj", "v_proj", "o_proj", "rotate" (RotateHalf), "core" (ScoreAttention) and,
            with ``qk_norm``, "q_norm" and "k_norm".
        """
        q, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        out = {"q_proj": _lin(self.dim, q, self.qkv_bias, self.dtype, self.quant),
               "k_proj": _lin(self.dim, kv, self.qkv_bias, self.dtype, self.quant),
               "v_proj": _lin(self.dim, kv, self.qkv_bias, self.dtype, self.quant),
               "o_proj": _lin(q, self.dim, self.o_bias, self.dtype, self.quant, self.segs),
               "rotate": RotateHalf(self.rot, self.head_dim),
               "core": ScoreAttention(self.heads, self.kv_heads, self.scale, self.softcap, self.upcast)}
        if self.qk_norm:
            nq = q if self.qk_norm_full else self.head_dim
            nk = kv if self.qk_norm_full else self.head_dim
            out["q_norm"] = DecoderNorm(nq, self.eps, self.norm_kind, self.upcast, self.dtype)
            out["k_norm"] = DecoderNorm(nk, self.eps, self.norm_kind, self.upcast, self.dtype)
        return out

    def forward(self, p, x, cos, sin, keep, cache=None, pos=None, raw=False):
        """Attend over the keys and values of the new tokens, or of the cache after writing them.

        Args:
            p: the parameter tree of this layer.
            x: hidden states [B, T, dim].
            cos: rotary cosines from ``RopeTable``.
            sin: rotary sines from ``RopeTable``.
            keep: bool mask, True where a query may attend to a key slot; it broadcasts against the scores
                [B, heads, T, S].
            cache: optional {"k": [B, kv_heads, S, head_dim], "v": ...} to write into.
            pos: int64 [T] slots of the new tokens in the cache; used with ``cache``.
            raw: return the attention output before o_proj, [B, T, heads * head_dim] (a tensor parallel
                rank contracts it per segment, truestar.onpolicy.tp); no cache.
        Returns:
            y [B, T, dim]; with ``cache``, the pair (y, {"k", "v"}) holding the updated cache.
        """
        B = x.shape[0]
        T = x.shape[1]
        hd = self.head_dim
        q = self.q_proj(p["q_proj"], x)
        k = self.k_proj(p["k_proj"], x)
        v = self.v_proj(p["v_proj"], x)
        if self.qk_norm and self.qk_norm_full:
            q = self.q_norm(p["q_norm"], q)
            k = self.k_norm(p["k_norm"], k)
        if self.clip_qkv > 0.0:
            q = ops.clamp(q, -self.clip_qkv, self.clip_qkv)
            k = ops.clamp(k, -self.clip_qkv, self.clip_qkv)
            v = ops.clamp(v, -self.clip_qkv, self.clip_qkv)
        q = ops.reshape(q, [B, T, self.heads, hd])
        k = ops.reshape(k, [B, T, self.kv_heads, hd])
        v = ops.reshape(v, [B, T, self.kv_heads, hd])
        if self.qk_norm and not self.qk_norm_full:
            q = self.q_norm(p["q_norm"], q)
            k = self.k_norm(p["k_norm"], k)
        q = self.rotate(ops.permute(q, [0, 2, 1, 3]), cos, sin)
        k = self.rotate(ops.permute(k, [0, 2, 1, 3]), cos, sin)
        v = ops.permute(v, [0, 2, 1, 3])
        if cache is not None:
            k = ops.index_copy(cache["k"], 2, pos, k)
            v = ops.index_copy(cache["v"], 2, pos, v)
        if self.anchor_row:
            # the anchor query (zeros, finite) whose mask is the row's real keys: the policy invariant
            # attention aligns its key blocks to the first of them (docs/ONPOLICY.md); dropped after
            q = ops.cat([ops.amax(q, dim=2, keepdim=True) * 0.0, q], dim=2)
            a = self.core(q, k, v, keep)
            a = a[:, :, 1:]
        else:
            a = self.core(q, k, v, keep)
        a = ops.reshape(ops.permute(a, [0, 2, 1, 3]), [B, T, self.heads * hd])
        if raw:
            return a
        y = self.o_proj(p["o_proj"], a)
        if cache is None:
            return y
        return y, {"k": k, "v": v}


@layer
class LatentAttention(Layer):
    """Multi head latent attention (DeepSeek V2/V3) as transformers computes it, with the keys and
    values expanded per head (the cache holds the expanded keys [.., nope + rope] and values
    [.., v_dim]). q = q_b(norm(q_a(x))) (or q_proj(x)); [latent, k_rot] = kv_a_proj_with_mqa(x);
    [k_nope, v] = kv_b(norm(latent)) per head; the rotary part of q and the one shared k_rot are
    rotated (interleaved layout when ``interleave``); k = [k_nope, k_rot].

    Args:
        dim: model width, an int.
        heads: number of heads, an int.
        q_lora: rank of the low rank query projection, an int; 0 means a plain q_proj.
        kv_lora: rank of the key value latent, an int.
        nope: key features per head without rotary, an int.
        rope: rotary key features, an int.
        v_dim: value features per head, an int.
        scale: attention score scale, a float.
        interleave: the rotary features are stored in pairs, default True.
        bias: the projections have biases, default False.
        upcast: dtype name of the softmax and norm math, default "f32".
        dtype: parameter dtype name, default "f32".
        quant: format of a quantized folder, a str, default "" (plain linears): every projection is then
            a QuantizedLinear (the two norms stay float).
    """

    dim: int
    heads: int
    q_lora: int
    kv_lora: int
    nope: int
    rope: int
    v_dim: int
    scale: float
    interleave: bool = True
    bias: bool = False
    upcast: str = "f32"
    dtype: str = "f32"
    quant: str = ""

    def children(self):
        """The child layers, under Hugging Face names.

        Returns:
            dict: "q_a_proj", "q_a_layernorm", "q_b_proj" (or a single "q_proj" without ``q_lora``),
            "kv_a_proj_with_mqa", "kv_a_layernorm", "kv_b_proj", "o_proj", "rotate" and "core".
        """
        qk = self.nope + self.rope
        out = {}
        qt = self.quant
        if self.q_lora > 0:
            out["q_a_proj"] = _lin(self.dim, self.q_lora, self.bias, self.dtype, qt)
            out["q_a_layernorm"] = DecoderNorm(self.q_lora, 1e-6, "llama", self.upcast, self.dtype)
            out["q_b_proj"] = _lin(self.q_lora, self.heads * qk, False, self.dtype, qt)
        else:
            out["q_proj"] = _lin(self.dim, self.heads * qk, False, self.dtype, qt)
        out["kv_a_proj_with_mqa"] = _lin(self.dim, self.kv_lora + self.rope, self.bias, self.dtype, qt)
        out["kv_a_layernorm"] = DecoderNorm(self.kv_lora, 1e-6, "llama", self.upcast, self.dtype)
        out["kv_b_proj"] = _lin(self.kv_lora, self.heads * (self.nope + self.v_dim), False, self.dtype, qt)
        out["o_proj"] = _lin(self.heads * self.v_dim, self.dim, self.bias, self.dtype, qt)
        out["rotate"] = RotateHalf(self.rope, self.rope, self.interleave)
        out["core"] = ScoreAttention(self.heads, self.heads, self.scale, 0.0, self.upcast)
        return out

    def forward(self, p, x, cos, sin, keep, cache=None, pos=None):
        """Multi head latent attention with keys and values expanded per head.

        Args:
            p: the parameter tree of this layer.
            x: hidden states [B, T, dim].
            cos: rotary cosines from ``RopeTable``.
            sin: rotary sines from ``RopeTable``.
            keep: bool mask, True where a query may attend to a key slot.
            cache: optional {"k": [B, heads, S, nope + rope], "v": [B, heads, S, v_dim]} to write into.
            pos: int64 [T] cache slots of the new tokens; used with ``cache``.
        Returns:
            y [B, T, dim]; with ``cache``, the pair (y, {"k", "v"}) holding the updated cache.
        """
        B = x.shape[0]
        T = x.shape[1]
        H = self.heads
        qk = self.nope + self.rope
        if self.q_lora > 0:
            q = self.q_b_proj(p["q_b_proj"], self.q_a_layernorm(p["q_a_layernorm"], self.q_a_proj(p["q_a_proj"], x)))
        else:
            q = self.q_proj(p["q_proj"], x)
        q = ops.permute(ops.reshape(q, [B, T, H, qk]), [0, 2, 1, 3])
        q_pass = q[..., :self.nope]
        q_rot = q[..., self.nope:]
        ckv = self.kv_a_proj_with_mqa(p["kv_a_proj_with_mqa"], x)
        lat = self.kv_a_layernorm(p["kv_a_layernorm"], ckv[..., :self.kv_lora])
        k_rot = ops.reshape(ckv[..., self.kv_lora:], [B, 1, T, self.rope])
        q_rot = self.rotate(q_rot, cos, sin)
        k_rot = self.rotate(k_rot, cos, sin)
        kv = ops.permute(ops.reshape(self.kv_b_proj(p["kv_b_proj"], lat), [B, T, H, self.nope + self.v_dim]),
                         [0, 2, 1, 3])
        k_nope = kv[..., :self.nope]
        v = kv[..., self.nope:]
        k = ops.cat([k_nope, ops.repeat_interleave(k_rot, H, 1)], dim=-1)
        q = ops.cat([q_pass, q_rot], dim=-1)
        if cache is not None:
            k = ops.index_copy(cache["k"], 2, pos, k)
            v = ops.index_copy(cache["v"], 2, pos, v)
        a = self.core(q, k, v, keep)
        y = self.o_proj(p["o_proj"], ops.reshape(ops.permute(a, [0, 2, 1, 3]), [B, T, H * self.v_dim]))
        if cache is None:
            return y
        return y, {"k": k, "v": v}


@layer
class DecoderMLP(Layer):
    """down_proj(act(gate_proj x) * up_proj x), Hugging Face names.

    Args:
        dim: model width, an int.
        hidden: hidden size, an int.
        act: "silu" (default), "gelu" or "gelu_tanh".
        bias: the projections have biases, default False.
        dtype: parameter dtype name, default "f32".
        quant: format of a quantized folder, a str, default "" (plain linears).
        segs: 1 (default), 2 or 4: down_proj as a ``TreeLinear`` segment tree.
    """

    dim: int
    hidden: int
    act: str = "silu"
    bias: bool = False
    dtype: str = "f32"
    quant: str = ""               # a quantized folder's format: the three projections are QuantizedLinear
    segs: int = 1                 # > 1: down_proj is a TreeLinear (tensor parallel invariant rows)

    def children(self):
        """The child layers.

        Returns:
            dict: "gate_proj", "up_proj" and "down_proj" (QuantizedLinear when ``quant`` is set).
        """
        return {"gate_proj": _lin(self.dim, self.hidden, self.bias, self.dtype, self.quant),
                "up_proj": _lin(self.dim, self.hidden, self.bias, self.dtype, self.quant),
                "down_proj": _lin(self.hidden, self.dim, self.bias, self.dtype, self.quant, self.segs)}

    def forward(self, p, x, raw=False):
        """down_proj(act(gate_proj x) * up_proj x).

        Args:
            p: the parameter tree of this layer.
            x: hidden states [..., dim].
            raw: return the input of down_proj, [..., hidden] (truestar.onpolicy.tp).
        Returns:
            tensor [..., dim]. ``act`` "silu" and "gelu" are exact; any other value is the tanh approximate gelu.
        """
        a = self.gate_proj(p["gate_proj"], x)
        if self.act == "silu":
            g = ops.silu(a)
        elif self.act == "gelu":
            g = ops.gelu(a)
        else:
            g = ops.gelu(a, approximate="tanh")
        h = g * self.up_proj(p["up_proj"], x)
        if raw:
            return h
        return self.down_proj(p["down_proj"], h)


@layer
class Experts(Layer):
    """Routed experts ``0 .. n - 1`` in the static form: ``out = sum_e where(routed(t, e),
    w(t, e) y_e(t), 0)`` in expert order; ``idx`` [N, k] the chosen experts, ``w`` [N, k] their
    weights. An unrouted expert adds an exact zero (never ``0 * y``).

    Args:
        n: number of experts, an int.
        dim: model width, an int.
        hidden: hidden size of each expert, an int.
        act: "silu" (default), "gelu" or "gelu_tanh".
        dtype: parameter dtype name, default "f32".
    """

    n: int
    dim: int
    hidden: int
    act: str = "silu"
    dtype: str = "f32"
    quant: str = ""               # a quantized folder: every expert's projections are QuantizedLinear

    def children(self):
        """The expert MLPs, keyed "0" to "n - 1"."""
        return {str(e): DecoderMLP(self.dim, self.hidden, self.act, False, self.dtype, quant=self.quant)
                for e in range(self.n)}

    def forward(self, p, h, idx, w):
        """Sum the routed experts' weighted outputs in expert order.

        Args:
            p: the parameter tree (one entry per expert).
            h: token states [N, dim].
            idx: int64 [N, k], the expert chosen for each of a token's k slots.
            w: routing weights [N, k].
        Returns:
            tensor [N, dim]; an expert a token is not routed to adds exactly zero.
        """
        out = ops.zeros_like(h)
        for e in range(self.n):
            hit = idx == e
            we = ops.sum(ops.where(hit, w, ops.zeros_like(w)), dim=-1, keepdim=True)
            y = self.parts[str(e)](p[str(e)], h)
            c = ops.where(ops.any(hit, dim=-1, keepdim=True), y * we, ops.zeros_like(y))
            if e == 0:
                out = c
            else:
                out = out + c
        return out


@layer
class SparseMoE(Layer):
    """A routed mixture of experts block with an optional shared expert (``truestar.models.MoESpec``
    holds the rule). Router "softmax": probabilities softmax(gate x) in ``upcast``, the top k
    (renormalized with ``norm_topk``). Router "sigmoid" (DeepSeek V3): scores sigmoid(gate x) in
    ``upcast``, chosen by scores + e_score_correction_bias within the ``topk_groups`` best groups
    (a group's score is the sum of its two best), weighted by the scores, renormalized with
    ``norm_eps`` and times ``route_scale``.

    Args:
        dim: model width, an int.
        n_experts: number of routed experts, an int.
        k: experts chosen per token, an int.
        inter: hidden size of each routed expert, an int.
        act: "silu" (default), "gelu" or "gelu_tanh".
        router: "softmax" (default) or "sigmoid".
        norm_topk: renormalize the chosen weights, default False.
        norm_eps: epsilon added to the renormalizing sum, a float, default 0.0.
        route_scale: factor on the routed weights, a float, default 1.0.
        groups: number of expert groups, an int, default 1.
        topk_groups: groups kept, an int, default 1.
        score_bias: the router has an e_score_correction_bias, default False.
        shared_inter: hidden size of the shared expert, an int, default 0 (none).
        shared_gate: scale the shared expert by a sigmoid gate, default False.
        shared_name: checkpoint name of the shared expert, default "shared_expert".
        upcast: dtype name the router runs in, default "f32".
        dtype: parameter dtype name, default "f32".
    """

    dim: int
    n_experts: int
    k: int
    inter: int
    act: str = "silu"
    router: str = "softmax"
    norm_topk: bool = False
    norm_eps: float = 0.0
    route_scale: float = 1.0
    groups: int = 1
    topk_groups: int = 1
    score_bias: bool = False
    shared_inter: int = 0
    shared_gate: bool = False
    shared_name: str = "shared_expert"
    upcast: str = "f32"
    dtype: str = "f32"
    quant: str = ""               # quantized experts and shared expert (the router gate stays float)

    def params(self):
        """The parameter spec.

        Returns:
            dict {"e_score_correction_bias": Param of shape [n_experts]} with ``score_bias``, else empty.
        """
        if self.score_bias:
            return {"e_score_correction_bias": Param((self.n_experts,), zeros)}
        return {}

    def children(self):
        """The child layers.

        Returns:
            dict: "gate" (Linear dim to n_experts), "experts" and, as configured, "shared" (``shared_inter``
            > 0) and "shared_expert_gate" (``shared_gate``).
        """
        out = {"gate": Linear(self.dim, self.n_experts, False, self.dtype),
               "experts": Experts(self.n_experts, self.dim, self.inter, self.act, self.dtype, quant=self.quant)}
        if self.shared_inter > 0:
            out["shared"] = DecoderMLP(self.dim, self.shared_inter, self.act, False, self.dtype, quant=self.quant)
        if self.shared_gate:
            out["shared_expert_gate"] = Linear(self.dim, 1, False, self.dtype)
        return out

    def forward(self, p, x, route=None, give_route=False):
        """Route each token to its top ``k`` experts and add the shared expert.

        Args:
            p: the parameter tree of this layer.
            x: hidden states [B, T, dim].
            route: optional int64 [B * T, k], experts to use instead of the router's choice (a
                sampler's recorded routes replayed by the trainer, truestar.onpolicy); the weights
                are still the router's probabilities of those experts.
            give_route: also return the experts used, int64 [B * T, k].
        Returns:
            tensor [B, T, dim]; with ``give_route`` the pair (it, the experts used).
        """
        B = x.shape[0]
        T = x.shape[1]
        N = B * T
        E = self.n_experts
        h = ops.reshape(x, [N, self.dim])
        if self.router == "softmax":
            logits = ops.cast(ops.linear(h, p["gate"]["w"]), self.upcast)
            probs = ops.softmax(logits, dim=-1)
            sel = probs
        else:
            logits = ops.linear(ops.cast(h, self.upcast), ops.cast(p["gate"]["w"], self.upcast))
            probs = ops.sigmoid(logits)
            sel = probs + ops.reshape(ops.cast(p["e_score_correction_bias"], self.upcast), [1, E])
            if self.groups > 1:
                G = self.groups
                per = E // G
                tg = self.topk_groups
                gs = ops.reshape(sel, [N, G, per])
                top, _ = ops.sort(gs, dim=-1, descending=True)
                gscore = ops.reshape(top[:, :, 0:1] + top[:, :, 1:2], [N, G])
                _, gorder = ops.sort(gscore, dim=-1, descending=True)
                chosen = ops.reshape(gorder[:, :tg], [N, tg, 1]) == ops.reshape(ops.arange(G), [1, 1, G])
                gkeep = ops.reshape(ops.any(chosen, dim=1), [N, G, 1])
                sel = ops.reshape(ops.where(gkeep, gs, ops.full_like(gs, float("-inf"))), [N, E])
        if route is None:
            _, order = ops.sort(sel, dim=-1, descending=True)
            idx = order[:, :self.k]
        else:
            idx = route
        w = ops.gather(probs, 1, idx)
        if self.norm_topk:
            if self.norm_eps > 0.0:
                w = w / (ops.sum(w, dim=-1, keepdim=True) + self.norm_eps)
            else:
                w = w / ops.sum(w, dim=-1, keepdim=True)
        if self.route_scale != 1.0:
            w = w * self.route_scale
        w = ops.cast(w, x.dtype)
        out = self.experts(p["experts"], h, idx, w)
        if self.shared_inter > 0:
            s = self.shared(p["shared"], h)
            if self.shared_gate:
                s = ops.sigmoid(self.shared_expert_gate(p["shared_expert_gate"], h)) * s
            out = out + s
        out = ops.reshape(out, [B, T, self.dim])
        if give_route:
            return out, idx
        return out


@layer
class DecoderBlock(Layer):
    """One decoder layer: pre norm (Llama family) or sandwich norms (Gemma); a dense MLP or a
    routed ``SparseMoE``; grouped query or latent (``mla``) attention.

    Args:
        dim: model width, an int.
        heads: number of query heads, an int.
        kv_heads: number of key value heads, an int.
        head_dim: size of one head, an int.
        hidden: dense MLP hidden size, an int.
        rot: rotated part of each head, an int.
        scale: attention score scale, a float.
        act: MLP activation, default "silu".
        eps: norm epsilon, a float, default 1e-6.
        norm_kind: "llama" (default) or "gemma".
        qkv_bias: q, k and v projections have biases, default False.
        o_bias: the output projection has a bias, default False.
        mlp_bias: the MLP projections have biases, default False.
        qk_norm: normalize q and k, default False.
        sandwich: Gemma style norms after attention and after the MLP, default False.
        softcap: attention score cap, a float, default 0.0.
        qk_norm_full: q and k norms over the whole projection, default False.
        clip_qkv: clamp q, k and v to [-c, c], a float, default 0.0.
        moe: SparseMoE fields after dim when the block is routed, a tuple, default () (dense MLP).
        mla: LatentAttention fields (q_lora, kv_lora, nope, rope, v_dim, interleave, bias), a tuple, default () (grouped query attention).
        upcast: dtype name of the norm and softmax math, default "f32".
        dtype: parameter dtype name, default "f32".
        quant: format of a quantized folder, default "".
        segs: 1 (default), 2 or 4: o_proj and the dense down_proj as ``TreeLinear`` segment trees.
    """

    dim: int
    heads: int
    kv_heads: int
    head_dim: int
    hidden: int
    rot: int
    scale: float
    act: str = "silu"
    eps: float = 1e-6
    norm_kind: str = "llama"
    qkv_bias: bool = False
    o_bias: bool = False
    mlp_bias: bool = False
    qk_norm: bool = False
    sandwich: bool = False
    softcap: float = 0.0
    qk_norm_full: bool = False
    clip_qkv: float = 0.0
    moe: tuple = ()               # SparseMoE fields after dim (experts, k, inter, ...) when routed
    mla: tuple = ()               # LatentAttention fields (q_lora, kv_lora, nope, rope, v_dim, interleave, bias)
    upcast: str = "f32"
    dtype: str = "f32"
    quant: str = ""               # quantized attention and dense MLP projections (QuantizedLinear)
    segs: int = 1                 # > 1: row parallel projections as segment trees (TreeLinear)
    anchor_row: bool = False      # keep carries a leading anchor query row (DecoderLM pad_attend_valid)

    def children(self):
        """The child layers, under Hugging Face names.

        Returns:
            dict: "input_layernorm", "self_attn" (DecoderAttention, or LatentAttention with ``mla``), "mlp"
            (DecoderMLP, or SparseMoE with ``moe``), "post_attention_layernorm" and, with ``sandwich``,
            "pre_feedforward_layernorm" and "post_feedforward_layernorm".
        """
        def norm():
            return DecoderNorm(self.dim, self.eps, self.norm_kind, self.upcast, self.dtype)
        if self.mla:
            q_lora, kv_lora, nope, rope, v_dim, inter, bias = self.mla
            attn = LatentAttention(self.dim, self.heads, q_lora, kv_lora, nope, rope, v_dim, self.scale, inter, bias,
                                   self.upcast, self.dtype, quant=self.quant)
        else:
            attn = DecoderAttention(self.dim, self.heads, self.kv_heads, self.head_dim, self.rot, self.scale,
                                    self.qkv_bias, self.o_bias, self.qk_norm, self.norm_kind, self.eps, self.softcap,
                                    self.qk_norm_full, self.clip_qkv, self.upcast, self.dtype, quant=self.quant,
                                    segs=self.segs, anchor_row=self.anchor_row)
        if self.moe:
            E, k, inter, router, norm_topk, norm_eps, route_scale, groups, tg, sb, sh, shg, shn = self.moe
            mlp = SparseMoE(self.dim, E, k, inter, self.act, router, norm_topk, norm_eps, route_scale, groups, tg,
                            sb, sh, shg, shn, self.upcast, self.dtype, quant=self.quant)
        else:
            mlp = DecoderMLP(self.dim, self.hidden, self.act, self.mlp_bias, self.dtype, quant=self.quant,
                             segs=self.segs)
        out = {"input_layernorm": norm(), "self_attn": attn, "post_attention_layernorm": norm(), "mlp": mlp}
        if self.sandwich:
            out["pre_feedforward_layernorm"] = norm()
            out["post_feedforward_layernorm"] = norm()
        return out

    def forward(self, p, x, cos, sin, keep, cache=None, pos=None, route=None, give_route=False):
        """Run one decoder layer with its residual connections.

        Args:
            p: the parameter tree of this layer.
            x: hidden states [B, T, dim].
            cos: rotary cosines from ``RopeTable``.
            sin: rotary sines from ``RopeTable``.
            keep: bool mask, True where a query may attend to a key slot.
            cache: optional {"k", "v"} of this layer's attention.
            pos: int64 [T] cache slots of the new tokens; used with ``cache``.
            route: optional int64 [B * T, k] experts replayed in a routed block (``SparseMoE``).
            give_route: a routed block also returns the experts it used (last in the result).
        Returns:
            x [B, T, dim]; with ``cache``, the pair (x, updated {"k", "v"}); with ``give_route`` on a
            routed block, the experts used [B * T, k] are appended.
        """
        routed = bool(self.moe)
        h = self.input_layernorm(p["input_layernorm"], x)
        if cache is None:
            a = self.self_attn(p["self_attn"], h, cos, sin, keep)
        else:
            a, cache = self.self_attn(p["self_attn"], h, cos, sin, keep, cache=cache, pos=pos)
        if self.sandwich:
            x = x + self.post_attention_layernorm(p["post_attention_layernorm"], a)
            m = self.mlp(p["mlp"], self.pre_feedforward_layernorm(p["pre_feedforward_layernorm"], x))
            x = x + self.post_feedforward_layernorm(p["post_feedforward_layernorm"], m)
        else:
            x = x + a
            hm = self.post_attention_layernorm(p["post_attention_layernorm"], x)
            if routed and (give_route or route is not None):
                m, idx = self.mlp(p["mlp"], hm, route, True)
            else:
                m = self.mlp(p["mlp"], hm)
            x = x + m
        if routed and give_route:
            if cache is None:
                return x, idx
            return x, cache, idx
        if cache is None:
            return x
        return x, cache


@layer
class DecoderLM(Layer):
    """A causal language model: ``logits = lm(p, ids, pos)`` for ids int64 [B, T] at positions pos
    int64 [T] (default 0 .. T - 1); with ``cache`` (``lm.init_cache``) ``logits, cache = lm(p, ids,
    pos, cache)``, the keys and values written at cache slots ``pos`` and every query attending to
    slots <= its own (and inside its window).

    Padded batches: ``valid`` bool [B, S] marks the key slots that hold real tokens (S = T without a
    cache, the capacity with one) and ``rpos`` int64 [B, T] gives each row's rotary positions; pos
    stays the slot index. A query attends to the valid causal slots and always to its own slot, so a
    padding query never sees an empty row (its output is not meaningful and is never attended to).

    Args:
        vocab: vocabulary size, an int.
        dim: model width, an int.
        depth: number of layers, an int.
        heads: number of query heads, an int.
        kv_heads: number of key value heads, an int.
        head_dim: size of one head, an int.
        hidden: dense MLP hidden size, an int.
        rot: rotated part of each head, an int.
        scale: attention score scale, a float.
        windows: per layer, 0 for full attention or a sliding window size, a tuple of ints.
        local_rope: per layer, use the local rotary table, a tuple of bools.
        act: MLP activation, default "silu".
        eps: norm epsilon, a float, default 1e-6.
        norm_kind: "llama" (default) or "gemma".
        qkv_bias: q, k and v projections have biases, default False.
        o_bias: the output projection has a bias, default False.
        mlp_bias: the MLP projections have biases, default False.
        qk_norm: normalize q and k, default False.
        sandwich: Gemma style norms, default False.
        attn_softcap: attention score cap, a float, default 0.0.
        final_softcap: logit cap, a float, default 0.0.
        embed_scale: factor on the embeddings, already rounded as transformers rounds it, a float, default 0.0 (none).
        tie: the output head shares the embedding, default False.
        qk_norm_full: q and k norms over the whole projection, default False.
        clip_qkv: clamp q, k and v to [-c, c], a float, default 0.0.
        rope_att: factor on cos and sin (yarn, longrope), a float, default 1.0.
        rope_switch: longrope uses the long table when max(rotary position) + 1 exceeds this, an int, default 0 (off).
        moe: SparseMoE fields for the layers in moe_layers, a tuple, default ().
        moe_layers: per layer, routed experts instead of the dense MLP, a tuple of bools, default ().
        mla: LatentAttention fields, a tuple, default () (grouped query attention).
        v_dim: value head size when it differs from head_dim (latent attention), an int, default 0.
        rope_base: the rotary base used by init(), a float, default 10000.0 (a loaded model's frequencies come from its config).
        embed_std: standard deviation of the drawn embedding, a float, default 1.0.
        upcast: dtype name of the norm and softmax math, default "f32".
        dtype: parameter dtype name, default "f32".
        quant: format of a quantized folder, default "".
        row_segments: 1 (default), 2 or 4: o_proj and the dense down_proj contract their input features as that
            many fixed segments added as a balanced tree (``TreeLinear``), the form tensor parallel ranks
            reproduce bitwise (truestar.onpolicy.tp).
        pad_attend_valid: False (default); True makes a padding query attend its row's real keys instead of
            only its own slot (its output is never used either way), so every query of a row has the same
            first attended key, the anchor of the policy invariant attention (truestar.onpolicy).
    """

    vocab: int
    dim: int
    depth: int
    heads: int
    kv_heads: int
    head_dim: int
    hidden: int
    rot: int
    scale: float
    windows: Tuple[int, ...]
    local_rope: Tuple[bool, ...]
    act: str = "silu"
    eps: float = 1e-6
    norm_kind: str = "llama"
    qkv_bias: bool = False
    o_bias: bool = False
    mlp_bias: bool = False
    qk_norm: bool = False
    sandwich: bool = False
    attn_softcap: float = 0.0
    final_softcap: float = 0.0
    embed_scale: float = 0.0      # 0: none; else the factor, already rounded as transformers rounds it
    tie: bool = False
    qk_norm_full: bool = False
    clip_qkv: float = 0.0
    rope_att: float = 1.0
    rope_switch: int = 0          # > 0: longrope, the long table when max(rotary position) + 1 > this
    moe: tuple = ()               # SparseMoE fields (see DecoderBlock) for the layers in moe_layers
    moe_layers: Tuple[bool, ...] = ()
    mla: tuple = ()
    v_dim: int = 0                # value head size when it differs from head_dim (MLA)
    rope_base: float = 10000.0    # frequencies drawn by init() (a loaded model's come from its config)
    embed_std: float = 1.0
    upcast: str = "f32"
    dtype: str = "f32"
    quant: str = ""               # a quantized folder (GPTQ, AWQ, FP8): every block's linear layers stay quantized
    row_segments: int = 1         # 2 or 4: o_proj and the dense down_proj as segment trees (truestar.onpolicy.tp)
    pad_attend_valid: bool = False   # a padding query attends its row's real keys, not only its own slot

    @property
    def has_local(self) -> bool:
        """True when any layer uses the local rotary table (``local_rope``)."""
        return any(self.local_rope)

    @property
    def has_long(self) -> bool:
        """True when a long rotary table is used above a position switch (``rope_switch`` > 0)."""
        return self.rope_switch > 0

    # names the pre fold truestar.nn.llama.Llama had
    @property
    def ffn(self) -> int:
        """The MLP width ``hidden`` (a name from the earlier Llama layer)."""
        return self.hidden

    @property
    def base(self) -> float:
        """The rotary base ``rope_base`` (a name from the earlier Llama layer)."""
        return self.rope_base

    @property
    def tied(self) -> bool:
        """True when the output projection shares the embedding table (``tie``)."""
        return self.tie

    def children(self):
        """The child layers.

        Returns:
            dict: "embed_tokens", the rotary tables "rope" (and "rope_long", "rope_local" when used), one
            DecoderBlock "l0" to "l<depth - 1>", "norm" and, unless ``tie``, "lm_head".
        """
        out = {"embed_tokens": Embedding(self.vocab, self.dim, self.embed_std, self.dtype),
               "rope": RopeTable(self.rot // 2, self.upcast, self.rope_att, "f32")}
        if self.has_long:
            out["rope_long"] = RopeTable(self.rot // 2, self.upcast, self.rope_att, "f32")
        if self.has_local:
            out["rope_local"] = RopeTable(self.rot // 2, self.upcast, 1.0, "f32")
        for i in range(self.depth):
            routed = bool(self.moe_layers) and self.moe_layers[i]
            out[f"l{i}"] = DecoderBlock(self.dim, self.heads, self.kv_heads, self.head_dim, self.hidden, self.rot,
                                        self.scale, self.act, self.eps, self.norm_kind, self.qkv_bias, self.o_bias,
                                        self.mlp_bias, self.qk_norm, self.sandwich, self.attn_softcap,
                                        self.qk_norm_full, self.clip_qkv, self.moe if routed else (), self.mla,
                                        self.upcast, self.dtype, quant=self.quant, segs=self.row_segments,
                                        anchor_row=self.pad_attend_valid and not self.mla)
        out["norm"] = DecoderNorm(self.dim, self.eps, self.norm_kind, self.upcast, self.dtype)
        if not self.tie:
            out["lm_head"] = Linear(self.dim, self.vocab, False, self.dtype)
        return out

    def init(self, seed: int = 0, rules=None):
        """Random weights from the config (``Layer.init``) with the rotary tables of ``rope_base``.

        Args:
            seed: int seed of the initializer keys, default 0.
            rules: initializer overrides as in Layer.init (a dict of fnmatch pattern to Init, or a function), default None.
        Returns:
            the parameter tree (a nested dict of tensors) with the rotary tables set to the frequencies of rope_base, float32.
        """
        import torch

        from .config import RopeSpec
        p = Layer.init(self, seed, rules)
        inv = RopeSpec(float(self.rope_base), self.rot).inv_freq()
        for k in ("rope", "rope_long", "rope_local"):
            if k in p:
                p[k] = {"inv": inv.clone().to(torch.float32)}
        return p

    def forward(self, p, ids, pos=None, cache=None, valid=None, rpos=None, routes=None, give_routes=False):
        """Compute next token logits.

        Args:
            p: the parameter tree.
            ids: int64 token ids [B, T].
            pos: int64 [T] slot of each token (default 0 to T - 1).
            cache: optional cache from ``init_cache``; the keys and values are written at slots ``pos``.
            valid: optional bool [B, S] marking key slots that hold real tokens (padded batches).
            rpos: optional int64 [B, T] rotary positions per row (padded batches).
            routes: optional int64 [routed layers, B, T, k], the experts each routed layer uses
                instead of its router's choice (replay of a sampler's routes, truestar.onpolicy).
            give_routes: also return the experts every routed layer used, int64 [routed layers, B, T, k].
        Returns:
            logits [B, T, vocab]; with ``cache``, the pair (logits, new cache dict); with ``give_routes``
            the routes are appended.
        """
        T = ids.shape[1]
        if pos is None:
            pos = ops.arange(T)
        x = self.embed_tokens(p["embed_tokens"], ids)
        if self.embed_scale != 0.0:
            x = x * self.embed_scale
        rows = rpos is not None
        rp = pos
        if rows:
            rp = rpos
        cos, sin = self.rope(p["rope"], rp, x, rows)
        if self.has_long:
            cos2, sin2 = self.rope_long(p["rope_long"], rp, x, rows)
            use_long = ops.amax(rp) >= self.rope_switch
            cos = ops.where(use_long, cos2, cos)
            sin = ops.where(use_long, sin2, sin)
        cos_l = cos
        sin_l = sin
        if self.has_local:
            cos_l, sin_l = self.rope_local(p["rope_local"], rp, x, rows)
        if cache is None:
            S = T
        else:
            S = cache["l0"]["k"].shape[2]
        rws = ops.reshape(pos, [T, 1])
        cols = ops.reshape(ops.arange(S), [1, S])
        causal = cols <= rws
        own = cols == rws
        vk = causal
        qv = None
        if valid is not None:
            vk = ops.reshape(valid, [valid.shape[0], 1, 1, S])
            if self.pad_attend_valid:
                qv = ops.reshape(ops.index_select(valid, 1, pos), [valid.shape[0], 1, T, 1])
        new = ()
        used = ()
        nr = 0
        B = ids.shape[0]
        for i in range(self.depth):
            key = "l" + str(i)
            w = self.windows[i]
            keep = causal
            if w > 0:
                keep = ops.where(causal, cols > rws - w, causal)
            if valid is not None:
                keep = ops.where(keep, vk, keep)
                keep = ops.where(keep, keep, own)
                if qv is not None:
                    # a padding query attends the row's real keys (its output is never read)
                    keep = ops.where(qv, keep, vk)
            if self.pad_attend_valid and not self.mla:
                # the anchor query row: the row's real keys only (no causality, no window), the first
                # row of every attention call; the policy invariant kernel aligns key blocks to its
                # first key, the sequence's first real token (truestar.onpolicy)
                if valid is None:
                    keep = ops.cat([cols >= 0, keep], dim=0)
                else:
                    keep = ops.cat([ops.where(vk, vk, vk), keep], dim=2)
            c = cos
            s = sin
            if self.local_rope[i]:
                c = cos_l
                s = sin_l
            routed = bool(self.moe_layers) and self.moe_layers[i]
            r = None
            if routed and routes is not None:
                r = ops.reshape(routes[nr], [B * T, routes.shape[3]])
            if routed and (give_routes or routes is not None):
                nr = nr + 1
            if routed and give_routes:
                if cache is None:
                    x, idx = self.parts[key](p[key], x, c, s, keep, None, None, r, True)
                else:
                    x, kv, idx = self.parts[key](p[key], x, c, s, keep, cache[key], pos, r, True)
                    new = new + (kv,)
                used = used + (ops.reshape(idx, [1, B, T, idx.shape[1]]),)
            elif cache is None:
                x = self.parts[key](p[key], x, c, s, keep, None, None, r)
            else:
                x, kv = self.parts[key](p[key], x, c, s, keep, cache=cache[key], pos=pos, route=r)
                new = new + (kv,)
        h = self.norm(p["norm"], x)
        if self.tie:
            logits = ops.linear(h, p["embed_tokens"]["w"])
        else:
            logits = self.lm_head(p["lm_head"], h)
        if self.final_softcap > 0.0:
            logits = ops.tanh(logits / self.final_softcap) * self.final_softcap
        if give_routes:
            rt = ops.cat(used, dim=0)
            if cache is None:
                return logits, rt
            return logits, dict(zip(cache.keys(), new)), rt
        if cache is None:
            return logits
        return logits, dict(zip(cache.keys(), new))

    @property
    def routed_layers(self) -> int:
        """Number of layers with routed experts (the first dim of ``routes``)."""
        return sum(1 for r in self.moe_layers if r) if self.moe else 0

    def _kv_dims(self):
        return self.head_dim, (self.v_dim or self.head_dim)

    def init_cache(self, batch: int, capacity: int):
        """A zero filled key value cache.

        Args:
            batch: batch size B.
            capacity: number of slots S.
        Returns:
            dict "l0" to "l<depth - 1>", each {"k": [B, kv_heads, S, head_dim], "v": [B, kv_heads, S, v_dim or
            head_dim]} in the model's dtype.
        """
        import torch

        from ..nn.core import _dtype
        dk, dv = self._kv_dims()
        dt = _dtype(self.dtype)
        return {f"l{i}": {"k": torch.zeros((batch, self.kv_heads, capacity, dk), dtype=dt),
                          "v": torch.zeros((batch, self.kv_heads, capacity, dv), dtype=dt)} for i in range(self.depth)}

    def cache_spec(self, batch="B", capacity="S"):
        """The cache as Tensor types, for annotating a native function.

        Args:
            batch: the batch dimension (default the symbol "B").
            capacity: the slot dimension (default the symbol "S").
        Returns:
            dict with the same keys as ``init_cache``, holding Tensor specs of the same shapes and dtype.
        """
        from ..frontend.types import Tensor
        dk, dv = self._kv_dims()
        tk = Tensor[batch, self.kv_heads, capacity, dk, self.dtype]
        tv = Tensor[batch, self.kv_heads, capacity, dv, self.dtype]
        return {f"l{i}": {"k": tk, "v": tv} for i in range(self.depth)}
