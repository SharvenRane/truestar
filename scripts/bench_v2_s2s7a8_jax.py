"""Plain jax models of the scoring v2 groups S2 and S7 (no Flax, no Optax), shared by
scripts/bench_v2_s2_train.py, bench_v2_s2_infer.py and bench_v2_s7.py (JAX child processes only: no torch here).

Parameters are a dict keyed by the torch state_dict names saved by scripts/bench_v2_s2s7a8_prep.py, so the JAX side
runs the same weights as the torch and Truestar sides. Images are NHWC (the layout XLA prefers on
GPU); convolution weights are stored HWIO once at load, outside every timer.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

DN = ("NHWC", "HWIO", "NHWC")


def load_params(npz, dtype=jnp.float32, device=None):
    """{torch name: jnp array}; 4D conv weights OIHW -> HWIO. Integer buffers (num_batches_tracked)
    are dropped."""
    p = {}
    for k in npz.files:
        if not k.startswith("w__"):
            continue
        n = k[3:]
        a = np.asarray(npz[k])
        if not np.issubdtype(a.dtype, np.floating):
            continue
        if a.ndim == 4:
            a = a.transpose(2, 3, 1, 0)
        a = jnp.asarray(a.astype(np.float32), dtype=dtype)
        p[n] = jax.device_put(a, device) if device is not None else a
    return p


def nchw_to_nhwc(x):
    return np.ascontiguousarray(np.asarray(x).transpose(0, 2, 3, 1))


def conv(x, w, stride=1, pad=0, groups=1, precision=None, bias=None):
    y = lax.conv_general_dilated(x, w.astype(x.dtype), (stride, stride), [(pad, pad), (pad, pad)],
                                 dimension_numbers=DN, feature_group_count=groups, precision=precision)
    if bias is not None:
        y = y + bias.astype(y.dtype)
    return y


def bn(x, p, pre, eps=1e-5):
    """Batch norm in eval form (running statistics); the affine is folded into one scale and shift
    computed in float32, applied in the activation dtype."""
    scale = p[pre + ".weight"].astype(jnp.float32) * lax.rsqrt(p[pre + ".running_var"].astype(jnp.float32) + eps)
    shift = p[pre + ".bias"].astype(jnp.float32) - p[pre + ".running_mean"].astype(jnp.float32) * scale
    return x * scale.astype(x.dtype) + shift.astype(x.dtype)


def maxpool3s2(x):
    init = np.array(-np.inf, dtype=x.dtype)   # concrete identity: lax picks the differentiable max pool
    return lax.reduce_window(x, init, lax.max, (1, 3, 3, 1), (1, 2, 2, 1), [(0, 0), (1, 1), (1, 1), (0, 0)])


def linear(x, p, pre, precision=None):
    w = p[pre + ".weight"].astype(x.dtype)
    y = jnp.dot(x, w.T, precision=precision)
    b = p.get(pre + ".bias")
    return y if b is None else y + b.astype(y.dtype)


# ----------------------------------------------------------------------------- ResNet (torchvision layout)
def resnet_layout(p):
    blocks = []
    for li in range(1, 5):
        n = 0
        while f"layer{li}.{n}.conv1.weight" in p:
            n += 1
        blocks.append(n)
    bottleneck = "layer1.0.conv3.weight" in p
    return blocks, bottleneck


def resnet(p, x, precision=None, layout=None):
    """x NHWC -> logits (float32). BN in eval form."""
    blocks, bott = layout or resnet_layout(p)
    c = lambda h, n, s=1, pd=0: conv(h, p[n], s, pd, precision=precision)  # noqa: E731
    h = jax.nn.relu(bn(c(x, "conv1.weight", 2, 3), p, "bn1"))
    h = maxpool3s2(h)
    for li, nb in enumerate(blocks, start=1):
        for bi in range(nb):
            pre = f"layer{li}.{bi}"
            s = 2 if (li > 1 and bi == 0) else 1
            idt = h
            if bott:
                o = jax.nn.relu(bn(c(h, pre + ".conv1.weight"), p, pre + ".bn1"))
                o = jax.nn.relu(bn(c(o, pre + ".conv2.weight", s, 1), p, pre + ".bn2"))
                o = bn(c(o, pre + ".conv3.weight"), p, pre + ".bn3")
            else:
                o = jax.nn.relu(bn(c(h, pre + ".conv1.weight", s, 1), p, pre + ".bn1"))
                o = bn(c(o, pre + ".conv2.weight", 1, 1), p, pre + ".bn2")
            if pre + ".downsample.0.weight" in p:
                idt = bn(c(h, pre + ".downsample.0.weight", s), p, pre + ".downsample.1")
            h = jax.nn.relu(o + idt)
    h = jnp.mean(h.astype(jnp.float32), axis=(1, 2)).astype(h.dtype)
    return linear(h, p, "fc", precision).astype(jnp.float32)


# ----------------------------------------------------------------------------- ConvNeXt T (torchvision layout)
def layernorm(x, p, pre, eps=1e-6):
    xf = x.astype(jnp.float32)
    mu = jnp.mean(xf, -1, keepdims=True)
    var = jnp.mean(jnp.square(xf - mu), -1, keepdims=True)
    y = (xf - mu) * lax.rsqrt(var + eps) * p[pre + ".weight"].astype(jnp.float32) + p[pre + ".bias"].astype(jnp.float32)
    return y.astype(x.dtype)


def convnext(p, x, precision=None):
    h = conv(x, p["features.0.0.weight"], 4, 0, bias=p["features.0.0.bias"], precision=precision)
    h = layernorm(h, p, "features.0.1")
    for st in (1, 3, 5, 7):
        if st > 1:
            h = layernorm(h, p, f"features.{st - 1}.0")
            h = conv(h, p[f"features.{st - 1}.1.weight"], 2, 0, bias=p[f"features.{st - 1}.1.bias"], precision=precision)
        j = 0
        while f"features.{st}.{j}.layer_scale" in p:
            pre = f"features.{st}.{j}"
            C = h.shape[-1]
            o = conv(h, p[pre + ".block.0.weight"], 1, 3, groups=C, bias=p[pre + ".block.0.bias"], precision=precision)
            o = layernorm(o, p, pre + ".block.2")
            o = linear(o, p, pre + ".block.3", precision)
            o = jax.nn.gelu(o, approximate=False)
            o = linear(o, p, pre + ".block.5", precision)
            h = h + o * p[pre + ".layer_scale"].reshape(-1).astype(o.dtype)
            j += 1
    h = jnp.mean(h.astype(jnp.float32), axis=(1, 2)).astype(h.dtype)
    h = layernorm(h, p, "classifier.0")
    return linear(h, p, "classifier.2", precision).astype(jnp.float32)


# ----------------------------------------------------------------------------- MobileNetV3 large (torchvision layout)
# (in, kernel, expanded, out, squeeze excite, activation, stride): the architecture table of the paper
MBV3L = [(16, 3, 16, 16, False, "RE", 1), (16, 3, 64, 24, False, "RE", 2), (24, 3, 72, 24, False, "RE", 1),
         (24, 5, 72, 40, True, "RE", 2), (40, 5, 120, 40, True, "RE", 1), (40, 5, 120, 40, True, "RE", 1),
         (40, 3, 240, 80, False, "HS", 2), (80, 3, 200, 80, False, "HS", 1), (80, 3, 184, 80, False, "HS", 1),
         (80, 3, 184, 80, False, "HS", 1), (80, 3, 480, 112, True, "HS", 1), (112, 3, 672, 112, True, "HS", 1),
         (112, 5, 672, 160, True, "HS", 2), (160, 5, 960, 160, True, "HS", 1), (160, 5, 960, 160, True, "HS", 1)]


def hswish(x):
    return x * jnp.clip(x + 3, 0, 6) / 6


def hsigmoid(x):
    return jnp.clip(x + 3, 0, 6) / 6


def mobilenet_v3_large(p, x, precision=None, eps=1e-3):
    act = {"RE": jax.nn.relu, "HS": hswish}
    h = hswish(bn(conv(x, p["features.0.0.weight"], 2, 1, precision=precision), p, "features.0.1", eps))
    for i, (cin, k, ce, cout, se, a, s) in enumerate(MBV3L, start=1):
        pre = f"features.{i}.block"
        j = 0
        o = h
        if ce != cin:
            o = act[a](bn(conv(o, p[f"{pre}.{j}.0.weight"], precision=precision), p, f"{pre}.{j}.1", eps))
            j += 1
        o = act[a](bn(conv(o, p[f"{pre}.{j}.0.weight"], s, (k - 1) // 2, groups=ce, precision=precision),
                      p, f"{pre}.{j}.1", eps))
        j += 1
        if se:
            q = jnp.mean(o.astype(jnp.float32), axis=(1, 2), keepdims=True).astype(o.dtype)
            q = jax.nn.relu(conv(q, p[f"{pre}.{j}.fc1.weight"], bias=p[f"{pre}.{j}.fc1.bias"], precision=precision))
            q = hsigmoid(conv(q, p[f"{pre}.{j}.fc2.weight"], bias=p[f"{pre}.{j}.fc2.bias"], precision=precision))
            o = o * q
            j += 1
        o = bn(conv(o, p[f"{pre}.{j}.0.weight"], precision=precision), p, f"{pre}.{j}.1", eps)
        h = o + h if (s == 1 and cin == cout) else o
    h = hswish(bn(conv(h, p["features.16.0.weight"], precision=precision), p, "features.16.1", eps))
    h = jnp.mean(h.astype(jnp.float32), axis=(1, 2)).astype(h.dtype)
    h = hswish(linear(h, p, "classifier.0", precision))
    return linear(h, p, "classifier.3", precision).astype(jnp.float32)


# ----------------------------------------------------------------------------- losses and optimizers (plain jax)
def cross_entropy(logits, y):
    lf = logits.astype(jnp.float32)
    lse = jax.nn.logsumexp(lf, axis=-1)
    picked = jnp.take_along_axis(lf, y[:, None], axis=-1)[:, 0]
    return jnp.mean(lse - picked)


def sgd_momentum(params, grads, bufs, lr, mom=0.9):
    """torch.optim.SGD(momentum) semantics: buf = mom * buf + g (the first step buf = g, which a zero
    initial buffer gives too), p -= lr * buf."""
    nb = jax.tree.map(lambda b, g: mom * b + g, bufs, grads)
    npar = jax.tree.map(lambda q, b: q - lr * b, params, nb)
    return npar, nb


def adamw(params, grads, m, v, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.01):
    """torch.optim.AdamW semantics (decoupled weight decay, bias corrected moments)."""
    t = t + 1
    m = jax.tree.map(lambda a, g: b1 * a + (1 - b1) * g, m, grads)
    v = jax.tree.map(lambda a, g: b2 * a + (1 - b2) * g * g, v, grads)
    c1 = 1 - b1 ** t
    c2 = 1 - b2 ** t
    params = jax.tree.map(lambda q, a, b: q * (1 - lr * wd) - lr * (a / c1) / (jnp.sqrt(b / c2) + eps), params, m, v)
    return params, m, v, t


# ----------------------------------------------------------------------------- MLPs
def mlp(p, x, acts, precision=None, prefix=""):
    """Sequential of Linear layers at indices 0, 2, 4, ... with acts between them."""
    idx = sorted({int(k[len(prefix):].split(".")[0]) for k in p if k.startswith(prefix) and k.endswith(".weight")})
    h = x
    for n, i in enumerate(idx):
        h = linear(h, p, f"{prefix}{i}", precision)
        if n < len(idx) - 1:
            h = acts(h)
    return h


# ----------------------------------------------------------------------------- Llama dense decode step (examples/llama_paged_decode.py)
def rms(x, w, eps):
    return x * lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + eps) * w


def rot_half(x):
    h = x.shape[-1] // 2
    return jnp.concatenate([-x[..., h:], x[..., :h]], -1)


def llama_dense_step(p, ids, pos, kc, vc, cfg, precision=None):
    """ids [B, T], pos int [T], caches [L, B, HKV, S, HD] -> logits, new caches (all T positions
    written; a position attends to cache slots <= its own)."""
    L, H, HKV, HD, eps = cfg["layers"], cfg["heads"], cfg["kv_heads"], cfg["head_dim"], cfg["eps"]
    B, T = ids.shape
    f = pos.astype(jnp.float32)[:, None] * p["inv_freq"]
    e = jnp.concatenate([f, f], -1)
    cos, sin = jnp.cos(e), jnp.sin(e)
    x = p["embed.weight"][ids]
    S = kc.shape[3]
    keep = (jnp.arange(S)[None, :] <= pos[:, None])[None, None]
    ks, vs = [], []
    rep = H // HKV
    for i in range(L):
        pre = f"blocks.{i}"
        hh = rms(x, p[pre + ".norm1"], eps)
        q = jnp.dot(hh, p[pre + ".q.weight"].T, precision=precision).reshape(B, T, H, HD).transpose(0, 2, 1, 3)
        k = jnp.dot(hh, p[pre + ".k.weight"].T, precision=precision).reshape(B, T, HKV, HD).transpose(0, 2, 1, 3)
        v = jnp.dot(hh, p[pre + ".v.weight"].T, precision=precision).reshape(B, T, HKV, HD).transpose(0, 2, 1, 3)
        q = q * cos + rot_half(q) * sin
        k = k * cos + rot_half(k) * sin
        kci = lax.dynamic_update_slice(kc[i], k, (0, 0, pos[0], 0))
        vci = lax.dynamic_update_slice(vc[i], v, (0, 0, pos[0], 0))
        qg = q.reshape(B, HKV, rep, T, HD)
        s = jnp.einsum("bgrtd,bgsd->bgrts", qg, kci, precision=precision) / math.sqrt(HD)
        s = jnp.where(keep[:, :, None], s, -jnp.inf)
        a = jax.nn.softmax(s, axis=-1)
        o = jnp.einsum("bgrts,bgsd->bgrtd", a, vci, precision=precision).reshape(B, H, T, HD)
        x = x + jnp.dot(o.transpose(0, 2, 1, 3).reshape(B, T, H * HD), p[pre + ".o.weight"].T, precision=precision)
        y = rms(x, p[pre + ".norm2"], eps)
        g = jnp.dot(y, p[pre + ".gate.weight"].T, precision=precision)
        u = jnp.dot(y, p[pre + ".up.weight"].T, precision=precision)
        x = x + jnp.dot(jax.nn.silu(g) * u, p[pre + ".down.weight"].T, precision=precision)
        ks.append(kci)
        vs.append(vci)
    logits = jnp.dot(rms(x, p["norm"], eps), p["lm_head.weight"].T, precision=precision)
    return logits, jnp.stack(ks), jnp.stack(vs)


def rel_err(out, ref):
    o = np.asarray(out, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    return float(np.abs(o - r).max() / max(np.abs(r).max(), 1e-300))
