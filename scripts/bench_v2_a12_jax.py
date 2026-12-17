"""Plain jax versions (no Flax, no Optax) of the scoring v2 A1 and A2 workloads (scripts/bench_v2_a1.py,
scripts/bench_v2_a2.py; ported from the research harness bench_v2/a12_jax.py). Runs in the JAX venv and
never imports torch. Params come from the torch state dicts that scripts/bench_v2_a12.py dumps (npz)
and are laid out once, before any timing, the way a jax program stores them: linear weights [in, out],
conv weights HWIO, images NHWC."""

from __future__ import annotations

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

HI = lax.Precision.HIGHEST


def load(path):
    z = np.load(path)
    sd = {k[3:]: z[k] for k in z.files if k.startswith("sd/")}
    ins = [z[f"in/{i}"] for i in range(sum(1 for k in z.files if k.startswith("in/")))]
    ref = {k[4:]: z[k] for k in z.files if k.startswith("ref/")}
    grad = {k[5:]: z[k] for k in z.files if k.startswith("grad/")}
    return sd, ins, ref, grad


def lin(x, w, b=None):
    y = jnp.matmul(x, w, precision=HI)
    return y if b is None else y + b


def T(w):
    return np.ascontiguousarray(w.T)


def layer_norm(x, g, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) * lax.rsqrt(v + eps) * g + b


# ----------------------------------------------------------------------------- MLPs


def mlp_a1_params(sd):
    return {k: (T(sd[f"{k}.weight"]), sd[f"{k}.bias"]) for k in ("a", "b", "c")}


def mlp_a1(p, x):
    g = lambda t: jax.nn.gelu(t, approximate=True)  # noqa: E731
    return lin(g(lin(g(lin(x, *p["a"])), *p["b"])), *p["c"])


def mlp_plan_params(sd):
    return [(T(sd[f"{i}.weight"]), sd[f"{i}.bias"]) for i in (0, 2, 4)]


def mlp_plan(p, x):
    h = jax.nn.gelu(lin(x, *p[0]), approximate=False)
    h = jax.nn.relu(lin(h, *p[1]))
    return jax.nn.softmax(lin(h, *p[2]), axis=-1)


# ----------------------------------------------------------------------------- encoder layer


def enc_params(sd, pre=""):
    W = sd[pre + "self_attn.in_proj_weight"]
    bb = sd[pre + "self_attn.in_proj_bias"]
    return {"qkv": (T(W), bb), "o": (T(sd[pre + "self_attn.out_proj.weight"]), sd[pre + "self_attn.out_proj.bias"]),
            "l1": (T(sd[pre + "linear1.weight"]), sd[pre + "linear1.bias"]),
            "l2": (T(sd[pre + "linear2.weight"]), sd[pre + "linear2.bias"]),
            "n1": (sd[pre + "norm1.weight"], sd[pre + "norm1.bias"]),
            "n2": (sd[pre + "norm2.weight"], sd[pre + "norm2.bias"])}


def enc_layer(p, x, heads=4):
    """nn.TransformerEncoderLayer (post norm, relu, no dropout), batch first [B, T, D]."""
    B, Tn, D = x.shape
    q, k, v = jnp.split(lin(x, *p["qkv"]), 3, axis=-1)
    sh = lambda t: t.reshape(B, Tn, heads, D // heads)  # noqa: E731  (jax's [B, T, N, H] layout)
    o = jax.nn.dot_product_attention(sh(q), sh(k), sh(v)).reshape(B, Tn, D)
    x = layer_norm(x + lin(o, *p["o"]), *p["n1"])
    return layer_norm(x + lin(jax.nn.relu(lin(x, *p["l1"])), *p["l2"]), *p["n2"])


# ----------------------------------------------------------------------------- resnet18 (NHWC)


def _bn(sd, k):
    return (sd[k + ".weight"], sd[k + ".bias"], sd[k + ".running_mean"], sd[k + ".running_var"])


def _hwio(w):
    return np.ascontiguousarray(w.transpose(2, 3, 1, 0))


def resnet_params(sd, style):
    """style "seq": bench_compile_cold's Sequential keys; "tv": torchvision resnet18 keys.
    Returns (params pytree, static strides)."""
    blocks, strides = [], []
    names = ([f"{i}" for i in range(4, 12)] if style == "seq" else
             [f"layer{l}.{j}" for l in range(1, 5) for j in range(2)])
    stride_of = [1, 1, 2, 1, 2, 1, 2, 1]
    dn = "down" if style == "seq" else "downsample"
    for n, s in zip(names, stride_of):
        b = {"c1": _hwio(sd[n + ".conv1.weight"]), "b1": _bn(sd, n + ".bn1"),
             "c2": _hwio(sd[n + ".conv2.weight"]), "b2": _bn(sd, n + ".bn2")}
        if f"{n}.{dn}.0.weight" in sd:
            b["dc"], b["db"] = _hwio(sd[f"{n}.{dn}.0.weight"]), _bn(sd, f"{n}.{dn}.1")
        blocks.append(b)
        strides.append(s)
    if style == "seq":
        stem = (_hwio(sd["0.weight"]), _bn(sd, "1"))
        fc = (T(sd["14.weight"]), sd["14.bias"])
    else:
        stem = (_hwio(sd["conv1.weight"]), _bn(sd, "bn1"))
        fc = (T(sd["fc.weight"]), sd["fc.bias"])
    return {"stem": stem, "blocks": blocks, "fc": fc}, tuple(strides)


def conv(x, w, s, pad):
    return lax.conv_general_dilated(x, w, (s, s), [(pad, pad), (pad, pad)],
                                    dimension_numbers=("NHWC", "HWIO", "NHWC"), precision=HI)


def bn(x, p, eps=1e-5):
    g, b, m, v = p
    return (x - m) * lax.rsqrt(v + eps) * g + b


def resnet18(p, x, strides):
    x = jax.nn.relu(bn(conv(x, p["stem"][0], 2, 3), p["stem"][1]))
    x = lax.reduce_window(x, -jnp.inf, lax.max, (1, 3, 3, 1), (1, 2, 2, 1), [(0, 0), (1, 1), (1, 1), (0, 0)])
    for b, s in zip(p["blocks"], strides):
        y = jax.nn.relu(bn(conv(x, b["c1"], s, 1), b["b1"]))
        y = bn(conv(y, b["c2"], 1, 1), b["b2"])
        sc = bn(conv(x, b["dc"], s, 0), b["db"]) if "dc" in b else x
        x = jax.nn.relu(y + sc)
    return lin(x.mean(axis=(1, 2)), *p["fc"])


# ----------------------------------------------------------------------------- decode step

DEC = dict(d=512, h=8, kv=2, hd=64, f=1408, n=256)


def decode_params(sd):
    p = {k: T(sd[f"{k}.weight"]) for k in ("q", "k", "v", "o", "up", "gate", "down")}
    p["n1"], p["n2"] = sd["n1.w"], sd["n2.w"]
    return p


def rms(x, w, eps=1e-5):
    return x * lax.rsqrt((x * x).mean(-1, keepdims=True) + eps) * w


def rot(x, cos, sin):
    h2 = x.shape[-1] // 2
    return x * cos + jnp.concatenate((-x[..., h2:], x[..., :h2]), axis=-1) * sin


def decode(p, x, cos, sin, pos, kc, vc):
    """Grouped KV cache [B, KV, N, HD] updated at pos (dynamic_update_slice; donated by the caller)."""
    h, kv, hd = DEC["h"], DEC["kv"], DEC["hd"]
    B = x.shape[0]
    a = rms(x, p["n1"])
    q = rot(lin(a, p["q"]).reshape(B, 1, h, hd).transpose(0, 2, 1, 3), cos, sin)
    k = rot(lin(a, p["k"]).reshape(B, 1, kv, hd).transpose(0, 2, 1, 3), cos, sin)
    v = lin(a, p["v"]).reshape(B, 1, kv, hd).transpose(0, 2, 1, 3)
    z = jnp.zeros((), pos.dtype)
    kc = lax.dynamic_update_slice(kc, k, (z, z, pos[0], z))
    vc = lax.dynamic_update_slice(vc, v, (z, z, pos[0], z))
    qg = q.reshape(B, kv, h // kv, 1, hd)
    s = jnp.einsum("bgrqd,bgnd->bgrqn", qg, kc, precision=HI) / np.sqrt(hd).astype(np.float32)
    o = jnp.einsum("bgrqn,bgnd->bgrqd", jax.nn.softmax(s, axis=-1), vc, precision=HI)
    o = o.reshape(B, h, 1, hd).transpose(0, 2, 1, 3).reshape(B, 1, h * hd)
    x = x + lin(o, p["o"])
    b = rms(x, p["n2"])
    return x + lin(jax.nn.silu(lin(b, p["gate"])) * lin(b, p["up"]), p["down"]), kc, vc


# ----------------------------------------------------------------------------- causal attention block


def attn_params(sd):
    return {"qkv": (T(sd["qkv.weight"]), sd["qkv.bias"]), "out": (T(sd["out.weight"]), sd["out.bias"])}


def attn_block(p, x, heads=8):
    """jax.nn.dot_product_attention: float32 takes the XLA path, which materializes the [B, N, T, T]
    scores. jax 0.12.1 has no memory efficient float32 attention on sm_89 (cuDNN needs 16 bit inputs;
    the Pallas Triton flash attention is no longer shipped, only Mosaic GPU kernels for Hopper and
    later), so this is the JAX side of the attention plan rows."""
    B, Tn, D = x.shape
    q, k, v = jnp.split(lin(x, *p["qkv"]).reshape(B, Tn, 3, heads, D // heads), 3, axis=2)
    q, k, v = q[:, :, 0], k[:, :, 0], v[:, :, 0]
    o = jax.nn.dot_product_attention(q, k, v, is_causal=True)
    return lin(o.reshape(B, Tn, D), *p["out"])


# ----------------------------------------------------------------------------- LM (bench_memory recompute)


def lm_params(sd, layers=6):
    return {"layers": [enc_params(sd, f"layers.{i}.") for i in range(layers)],
            "head": (T(sd["head.weight"]), sd["head.bias"])}


def lm_loss(p, x, y, remat=False):
    layer = jax.checkpoint(enc_layer) if remat else enc_layer
    for lp in p["layers"]:
        x = layer(lp, x)
    out = lin(x, *p["head"])
    V = out.shape[-1]
    lp_ = jax.nn.log_softmax(out[:, :-1].reshape(-1, V), axis=-1)
    return -jnp.take_along_axis(lp_, y[:, 1:].reshape(-1, 1), axis=-1).mean()




# ----------------------------------------------------------------------------- Llama (A2 pt / jx rows)

LL = dict(vocab=8192, d=512, layers=8, h=8, hd=64, f=1408)


def llama_params(sd):
    blocks = []
    for i in range(LL["layers"]):
        n = f"blocks.{i}."
        blocks.append({"an": sd[n + "attn_norm.weight"], "mn": sd[n + "mlp_norm.weight"],
                       **{k: T(sd[n + k + ".weight"]) for k in ("wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down")}})
    return {"emb": sd["emb.weight"], "blocks": blocks, "norm": sd["norm.weight"], "head": T(sd["head.weight"])}


def rope_tables(seq, hd):
    inv = 1.0 / 10000.0 ** (np.arange(0, hd, 2, dtype=np.float64) / hd)
    fr = np.arange(seq, dtype=np.float64)[:, None] * inv[None]
    fr = np.concatenate((fr, fr), axis=-1)
    return np.cos(fr).astype(np.float32), np.sin(fr).astype(np.float32)


def llama_block(b, x, cos, sin):
    h, hd = LL["h"], LL["hd"]
    B, Tn, D = x.shape
    a = rms(x, b["an"])
    heads = lambda t: t.reshape(B, Tn, h, hd)  # noqa: E731  ([B, T, N, H])
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    q, k, v = rot(heads(lin(a, b["wq"])), c, s), rot(heads(lin(a, b["wk"])), c, s), heads(lin(a, b["wv"]))
    o = jax.nn.dot_product_attention(q, k, v, is_causal=True).reshape(B, Tn, D)
    x = x + lin(o, b["wo"])
    m = rms(x, b["mn"])
    return x + lin(jax.nn.silu(lin(m, b["w_gate"])) * lin(m, b["w_up"]), b["w_down"])


def llama_loss(p, tokens, cos, sin, remat=False):
    blk = jax.checkpoint(llama_block) if remat else llama_block
    x = jnp.take(p["emb"], tokens, axis=0)
    for b in p["blocks"]:
        x = blk(b, x, cos, sin)
    logits = lin(rms(x, p["norm"]), p["head"])
    V = logits.shape[-1]
    lp = jax.nn.log_softmax(logits[:, :-1].reshape(-1, V), axis=-1)
    return -jnp.take_along_axis(lp, tokens[:, 1:].reshape(-1, 1), axis=-1).mean()


def adamw_update(p, g, st, lr=1e-4, b1=0.9, b2=0.999, eps=1e-8, wd=0.01):
    """torch.optim.AdamW semantics (decoupled decay, bias corrected)."""
    m, v, t = st
    t = t + 1
    m = jax.tree.map(lambda m_, g_: b1 * m_ + (1 - b1) * g_, m, g)
    v = jax.tree.map(lambda v_, g_: b2 * v_ + (1 - b2) * g_ * g_, v, g)
    c1 = 1 - b1 ** t.astype(jnp.float32)
    c2 = 1 - b2 ** t.astype(jnp.float32)
    p = jax.tree.map(lambda p_, m_, v_: p_ * (1 - lr * wd) - lr * (m_ / c1) / (jnp.sqrt(v_ / c2) + eps), p, m, v)
    return p, (m, v, t)


def sgdm_update(p, g, buf, lr=1e-3, mom=0.9):
    """torch.optim.SGD(momentum) semantics: buf = mom * buf + g; p -= lr * buf."""
    buf = jax.tree.map(lambda b_, g_: mom * b_ + g_, buf, g)
    return jax.tree.map(lambda p_, b_: p_ - lr * b_, p, buf), buf
