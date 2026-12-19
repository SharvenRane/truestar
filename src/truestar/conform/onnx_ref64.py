"""float64 rules for ONNX ops whose onnx reference implementation computes in a lower precision.

The onnx package's reference ``LinearAttention`` (onnx 1.22) casts every operand to float32 and
keeps its state in float32, whatever the input dtype. Evaluating a file "in float64" with it
would hide a lowering error of about 1e-7. This module gives the evaluator a rule written from
the operator's definition in the ONNX specification (opset 27), carried out in float64:

* the operands are 3D packed ``[B, T, heads * d]`` and are unpacked per head;
* ``linear``: S_t = S_{t-1} + k_t v_t^T; ``gated``: S_t = exp(g_t) S_{t-1} + k_t v_t^T;
  ``delta``: S_t = S_{t-1} + beta_t k_t (v_t - S_{t-1}^T k_t)^T;
  ``gated_delta``: S_t = exp(g_t) S_{t-1} + beta_t k_t (v_t - exp(g_t) S_{t-1}^T k_t)^T;
  o_t = scale S_t^T q_t, scale 0 meaning 1 / sqrt(d_k);
* a decay of shape ``[B, T, H_kv]`` scales a head's whole state, one of ``[B, T, H_kv * d_k]``
  scales the state's rows (the key channels);
* query head h reads key and value head ``h // (q_num_heads / kv_num_heads)``.

It is independent of Truestar's own recurrence (truestar.linattn.reference): the deploy check
compares the two, so a wrong mapping from the IR op to the ONNX op shows as a difference.
"""

from __future__ import annotations

from typing import List

import numpy as np


def _linear_attention64(query, key, value, past_state=None, decay=None, beta=None, *, q_num_heads: int,
                        kv_num_heads: int, scale: float = 0.0, update_rule: str = "gated_delta"):
    q = np.asarray(query, np.float64)
    k = np.asarray(key, np.float64)
    v = np.asarray(value, np.float64)
    B, T, _ = q.shape
    Hq, Hk = int(q_num_heads), int(kv_num_heads)
    dk = q.shape[-1] // Hq
    dv = v.shape[-1] // Hk
    q = q.reshape(B, T, Hq, dk)
    k = k.reshape(B, T, Hk, dk)
    v = v.reshape(B, T, Hk, dv)
    scale = float(scale) if scale else 1.0 / np.sqrt(dk)
    gated = update_rule in ("gated", "gated_delta")
    delta = update_rule in ("delta", "gated_delta")
    if gated:
        g = np.asarray(decay, np.float64)
        g = g.reshape(B, T, Hk, 1, 1) if g.shape[-1] == Hk else g.reshape(B, T, Hk, dk, 1)
    if delta:
        b = np.asarray(beta, np.float64)
        b = np.broadcast_to(b.reshape(B, T, -1), (B, T, Hk)) if b.shape[-1] in (1, Hk) else b
    S = np.zeros((B, Hk, dk, dv)) if past_state is None else np.array(past_state, np.float64)
    group = Hq // Hk
    out = np.zeros((B, T, Hq, dv))
    for t in range(T):
        if gated:
            S = np.exp(g[:, t]) * S
        kt = k[:, t]                                    # [B, Hk, dk]
        if delta:
            pred = np.einsum("bhkv,bhk->bhv", S, kt)    # S^T k
            u = b[:, t][:, :, None] * (v[:, t] - pred)
        else:
            u = v[:, t]
        S = S + kt[:, :, :, None] * u[:, :, None, :]
        for h in range(Hq):
            out[:, t, h] = scale * np.einsum("bkv,bk->bv", S[:, h // group], q[:, t, h])
    return out.reshape(B, T, Hq * dv), S


def new_ops(model) -> List[type]:
    """OpRun classes to hand the onnx ReferenceEvaluator for ``model``: float64 rules for the ops
    it uses whose built in reference computes in float32."""
    used = {n.op_type for n in model.graph.node}
    if not used & set(_RULES):
        return []
    from onnx.reference.op_run import OpRun

    # onnx 1.24 evaluates with the opset 29 schemas, which add attributes (CausalConvWithState
    # dilation, LinearAttention v_num_heads) and pass their defaults to every call. Truestar writes
    # opset 27 files that never set them: the default is accepted, any other value has no float64
    # rule here and is refused, so the check reports TS1786 instead of computing something else.
    class CausalConvWithState(OpRun):
        op_domain = ""

        def _run(self, input, weight, bias=None, past_state=None, activation=None, dilation=None):
            if dilation not in (None, 1):
                raise NotImplementedError(f"[TS1786] CausalConvWithState dilation={dilation} has no float64 rule")
            return _causal_conv64(input, weight, bias, past_state,
                                  activation if activation is not None else getattr(self, "activation", "none"))

    class LinearAttention(OpRun):
        op_domain = ""

        def _run(self, query, key, value, past_state=None, decay=None, beta=None, chunk_size=None,
                 kv_num_heads=None, q_num_heads=None, scale=None, update_rule=None, v_num_heads=None):
            kv = kv_num_heads or self.kv_num_heads
            if v_num_heads not in (None, 0, kv):
                raise NotImplementedError(f"[TS1786] LinearAttention v_num_heads={v_num_heads} != kv_num_heads={kv} "
                                          "has no float64 rule")
            o, S = _linear_attention64(query, key, value, past_state, decay, beta,
                                       q_num_heads=q_num_heads or self.q_num_heads,
                                       kv_num_heads=kv,
                                       scale=self.scale if scale is None else scale,
                                       update_rule=update_rule or self.update_rule)
            return o, S

    # onnx 1.24's own LayerNormalization (and RMSNormalization) computes in float32 when
    # stash_type is 1, the default. Here the whole computation stays in float64, so a file
    # evaluated "in float64" is not rounded to float32 at its normalizations.
    class LayerNormalization(OpRun):
        op_domain = ""

        def _run(self, X, Scale, B=None, axis=None, epsilon=None, stash_type=None):
            return _layer_norm64(X, Scale, B, -1 if axis is None else axis, 1e-5 if epsilon is None else epsilon)

    class RMSNormalization(OpRun):
        op_domain = ""

        def _run(self, X, scale, axis=None, epsilon=None, stash_type=None):
            return (_rms_norm64(X, scale, -1 if axis is None else axis, 1e-5 if epsilon is None else epsilon),)

    ops = {"LinearAttention": LinearAttention, "CausalConvWithState": CausalConvWithState,
           "LayerNormalization": LayerNormalization, "RMSNormalization": RMSNormalization}
    return [ops[name] for name in _RULES if name in used]


_RULES = ("LinearAttention", "CausalConvWithState", "LayerNormalization", "RMSNormalization")


def _norm_axes(x, axis):
    a = int(axis) % x.ndim
    return tuple(range(a, x.ndim))


def _layer_norm64(x, scale, bias, axis, eps):
    """LayerNormalization-17 in float64, from the ONNX specification: mean and variance over the
    axes from ``axis`` to the last, Y = (X - mean) / sqrt(var + epsilon) * Scale + B; the optional
    Mean and InvStdDev outputs keep the reduced axes as size 1."""
    x = np.asarray(x, np.float64)
    axes = _norm_axes(x, axis)
    mean = x.mean(axis=axes, keepdims=True)
    d = x - mean
    inv = 1.0 / np.sqrt((d * d).mean(axis=axes, keepdims=True) + float(eps))
    y = d * inv * np.asarray(scale, np.float64)
    if bias is not None:
        y = y + np.asarray(bias, np.float64)
    return y, mean, inv


def _rms_norm64(x, scale, axis, eps):
    """RMSNormalization-23 in float64, from the ONNX specification:
    Y = X / sqrt(mean(X^2) + epsilon) * scale, the mean over the axes from ``axis`` to the last."""
    x = np.asarray(x, np.float64)
    ms = (x * x).mean(axis=_norm_axes(x, axis), keepdims=True)
    return x / np.sqrt(ms + float(eps)) * np.asarray(scale, np.float64)


def _causal_conv64(x, w, b, past, activation):
    """CausalConvWithState-27 in float64, from the ONNX specification: the input after the past
    state (zeros without one), a depthwise causal convolution with w [C, 1, k], the bias, SiLU when
    asked, and the last k - 1 steps of that padded sequence as the present state. onnx 1.22's own
    reference computes its SiLU in float32."""
    x = np.asarray(x, np.float64)
    w = np.asarray(w, np.float64)
    B, C, L = x.shape
    k = w.shape[-1]
    pad = np.zeros((B, C, k - 1)) if past is None else np.asarray(past, np.float64)
    z = np.concatenate([pad, x], axis=2)
    y = np.zeros((B, C, L))
    for j in range(k):
        y += w[None, :, 0, j, None] * z[:, :, j:j + L]
    if b is not None:
        y += np.asarray(b, np.float64)[None, :, None]
    act = activation.decode() if isinstance(activation, bytes) else activation
    if act in ("silu", "swish"):
        y = y / (1.0 + np.exp(-y))
    return y, z[:, :, z.shape[2] - (k - 1):]
