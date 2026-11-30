"""TensorFlow side of the fair benchmark (WSL venv ``bench``): ``tf.function(jit_compile=True)``.

    python fb_tf.py --workload mlp --cfg infer_fp32 --tool tf_xla --phase cold --data D --out J

Settings: XLA compilation of every timed function (TensorFlow's recommended fast path), TF32 off
for float32 configs (``enable_tensor_float_32_execution(False)``) and on for the tf32 config, NHWC
images, GPU memory growth on. TensorFlow core has no fused attention op, so attention is written
as softmax(q k^T / sqrt(d)) v, the way Keras MultiHeadAttention computes it, and XLA fuses what it
can. The KV cache is a tf.Variable updated with XLA's dynamic_update_slice. Timing: wall clock
around the call and ``tf.test.experimental.sync_devices()``, after an L2 flush.
"""

from __future__ import annotations

import time

T_PROC = time.perf_counter()

import argparse  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fb_common as C  # noqa: E402

TOOLS = {w: ["tf_xla"] for w in ("mlp", "tel", "resnet18", "decode", "kvattn", "matmul", "attn")}
LR, B1, B2, EPS, WD = 1e-3, 0.9, 0.999, 1e-8, 0.01


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--tool", default="tf_xla")
    ap.add_argument("--phase", default="cold")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=C.ROUNDS)
    ap.add_argument("--calls", type=int, default=C.CALLS)
    a = ap.parse_args()
    res = {"workload": a.workload, "cfg": a.cfg, "tool": a.tool, "phase": a.phase, "framework": "tensorflow",
           "host": C.host_info(), "env": {"TF_XLA_FLAGS": os.environ.get("TF_XLA_FLAGS")}}
    t0 = time.perf_counter()
    import numpy as np
    import tensorflow as tf
    res["import_s"] = time.perf_counter() - t0
    try:
        if not tf.config.list_physical_devices("GPU"):
            raise RuntimeError("TensorFlow sees no GPU (it would silently run on the CPU)")
        tf.config.set_soft_device_placement(False)
        for g in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(g, True)
        tf32 = a.cfg.startswith("tf32")
        tf.config.experimental.enable_tensor_float_32_execution(tf32)
        bf = ("bf16" in a.cfg) or a.cfg.startswith(("b1_", "b8_"))
        dt = tf.bfloat16 if bf else tf.float32
        res["flags"] = {"tensor_float_32_execution": tf.config.experimental.tensor_float_32_execution_enabled(),
                        "dtype": "bfloat16" if bf else "float32", "jit_compile": True}
        res["versions"] = {"tensorflow": tf.__version__,
                           "cuda_build": tf.sysconfig.get_build_info().get("cuda_version"),
                           "cudnn_build": tf.sysconfig.get_build_info().get("cudnn_version")}
        res["gpu"] = str(tf.config.list_physical_devices("GPU"))
        d = dict(np.load(os.path.join(a.data, f"{a.workload}__{a.cfg}.npz")))
        W = {k[3:]: v for k, v in d.items() if k.startswith("w__") and not k.endswith("num_batches_tracked")}
        ins = [d[f"in_{i}"] for i in range(10) if f"in_{i}" in d]
        sync = tf.test.experimental.sync_devices
        train = a.cfg.startswith("train")
        with tf.device("/GPU:0"):
            net, args, post, W2 = build(a.workload, a.cfg, W, ins, dt, tf, np)
            if not train:
                f = tf.function(net, jit_compile=True)

                def call():
                    return f(*args)
                t1 = time.perf_counter()
                out = call()
                sync()
                res["first_call_s"] = res["compile_s"] = time.perf_counter() - t1
                res["errors"] = {"out": C.errors(post(out), d["ref_out"])}
            else:
                x = args[0]
                y = tf.constant(d["target"].astype(np.int32 if a.workload != "tel" else np.float32))
                trainable = [k for k in W2 if not (k.endswith("running_mean") or k.endswith("running_var"))]
                P = {k: tf.Variable(tf.constant(W2[k], tf.float32), name=k.replace(".", "_")) for k in trainable}
                K = {k: tf.constant(W2[k], tf.float32) for k in W2 if k not in P}
                Mv = {k: tf.Variable(tf.zeros_like(P[k])) for k in P}
                Vv = {k: tf.Variable(tf.zeros_like(P[k])) for k in P}
                tvar = tf.Variable(0.0)
                sgd = "sgd" in a.cfg

                def loss_of(xx, yy):
                    out = net(xx, {**K, **P})
                    if a.workload == "tel":
                        return tf.reduce_mean((out - yy) ** 2), out
                    return tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(yy, out)), out

                def grads(xx, yy):
                    with tf.GradientTape() as tape:
                        loss, out = loss_of(xx, yy)
                    g = tape.gradient(loss, [P[k] for k in trainable])
                    return loss, out, g

                def step(xx, yy):
                    loss, _, g = grads(xx, yy)
                    t = tvar + 1.0
                    for k, gk in zip(trainable, g):
                        if sgd:
                            b = tf.where(tvar == 0.0, gk, 0.9 * Mv[k] + gk)
                            Mv[k].assign(b)
                            P[k].assign_sub(1e-2 * b)
                        else:
                            m = B1 * Mv[k] + (1 - B1) * gk
                            v = B2 * Vv[k] + (1 - B2) * gk * gk
                            Mv[k].assign(m)
                            Vv[k].assign(v)
                            c1, c2 = 1 - tf.pow(B1, t), 1 - tf.pow(B2, t)
                            P[k].assign(P[k] * (1 - LR * WD) - (LR / c1) * m / (tf.sqrt(v) / tf.sqrt(c2) + EPS))
                    tvar.assign(t)
                    return loss
                f = tf.function(step, jit_compile=True)

                def call():
                    return f(x, y)
                t1 = time.perf_counter()
                call()
                sync()
                res["first_call_s"] = res["compile_s"] = time.perf_counter() - t1
                # correctness probe after the timed first call, from the initial weights again
                res["process_to_first_result_s_pre_probe"] = time.perf_counter() - T_PROC
                saved = {k: v.numpy() for k, v in P.items()}
                for k in P:
                    P[k].assign(tf.constant(W2[k], tf.float32))
                gf = tf.function(grads, jit_compile=True)
                lval, outv, g = gf(x, y)
                sync()
                errs = {"loss_abs": abs(float(lval) - float(d["ref_loss"])),
                        "loss_rel": abs(float(lval) - float(d["ref_loss"])) / abs(float(d["ref_loss"]))}
                worst, wn, l2 = 0.0, None, []
                for k, gv in zip(trainable, g):
                    gn = gv.numpy().astype(np.float64)
                    if gn.ndim == 4:
                        gn = gn.transpose(3, 2, 0, 1)
                    e = C.errors(gn, d["ref_grad__" + k])
                    l2.append(e.get("rel_l2", float("nan")))
                    if e.get("max_rel_to_max", 0) > worst:
                        worst, wn = e["max_rel_to_max"], k
                errs.update({"grad_worst_max_rel_to_max": worst, "grad_worst_param": wn,
                             "grad_median_rel_l2": float(np.median(l2)), "grads_compared": len(l2),
                             "out": C.errors(post(outv), d["ref_out"])})
                res["errors"] = errs
                for k in P:                     # back to where the timed run left the weights
                    P[k].assign(saved[k])
            res["time_to_first_result_s"] = res["first_call_s"]
            res["process_to_first_result_s"] = time.perf_counter() - T_PROC
            if a.phase == "warm":
                C.write_json(a.out, res)
                return
            buf = tf.Variable(tf.zeros((32 * 1024 * 1024,), tf.float32))
            fl = tf.function(lambda: buf.assign_add(tf.ones_like(buf)), jit_compile=True)

            def flush():
                fl()

            for _ in range(C.WARMUP):
                call()
            sync()
            res["timing"] = C.measure(call, sync, flush, [os.getpid()], a.rounds, a.calls)
            try:
                res["peak_mem_mib"] = tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2 ** 20
            except Exception:   # noqa: BLE001
                pass
    except Exception as e:   # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()[-6000:]
    C.write_json(a.out, res)


def build(workload, cfg, W, ins, dt, tf, np):
    """(net, device args, post(out) -> float64 numpy in the reference layout, weights as used).
    Inference nets take only the args; train nets take (x, params)."""
    train = cfg.startswith("train")

    def c(x, dtype=None):
        return tf.constant(x, dtype=dtype if dtype is not None else (dt if x.dtype.kind == "f" else None))

    def post(o):
        if isinstance(o, (tuple, list)):
            o = o[0]
        return tf.cast(o, tf.float32).numpy().astype(np.float64)

    def lin(x, p, n, bias=True):
        y = tf.matmul(x, p[n + ".weight"], transpose_b=True)
        return y + p[n + ".bias"] if bias else y

    def attn(q, k, v, causal=False):         # [B, H, T, D]
        s = tf.matmul(q, k, transpose_b=True) * (1.0 / math.sqrt(q.shape[-1]))
        if causal:
            T = q.shape[2]
            mask = tf.linalg.band_part(tf.ones((T, T), tf.bool), -1, 0)
            s = tf.where(mask, s, tf.constant(-float("inf"), s.dtype))
        return tf.matmul(tf.nn.softmax(s, axis=-1), v)

    P = {k: c(v) for k, v in W.items()}

    def wrap(net):
        if train:
            return net, [c(ins[0], tf.float32)], post, W
        return (lambda x: net(x, P)), [c(ins[0])], post, W

    if workload == "mlp":
        def net(x, p):
            x = tf.nn.gelu(lin(x, p, "fc1"), approximate=True)
            x = tf.nn.gelu(lin(x, p, "fc2"), approximate=True)
            return lin(x, p, "fc3")
        return wrap(net)

    if workload == "tel":
        H = 8

        def ln(x, p, n):
            xf = tf.cast(x, tf.float32)
            mu, var = tf.nn.moments(xf, axes=[-1], keepdims=True)
            return tf.cast((xf - mu) * tf.math.rsqrt(var + 1e-5), x.dtype) * p[n + ".weight"] + p[n + ".bias"]

        def net(x, p):
            Bn, T, D = x.shape
            qkv = tf.matmul(x, p["self_attn.in_proj_weight"], transpose_b=True) + p["self_attn.in_proj_bias"]
            q, k, v = tf.split(qkv, 3, axis=-1)

            def heads(t):
                return tf.transpose(tf.reshape(t, (Bn, T, H, D // H)), (0, 2, 1, 3))
            o = tf.reshape(tf.transpose(attn(heads(q), heads(k), heads(v)), (0, 2, 1, 3)), (Bn, T, D))
            o = tf.matmul(o, p["self_attn.out_proj.weight"], transpose_b=True) + p["self_attn.out_proj.bias"]
            x = ln(x + o, p, "norm1")
            return ln(x + lin(tf.nn.relu(lin(x, p, "linear1")), p, "linear2"), p, "norm2")
        return wrap(net)

    if workload == "resnet18":
        W = {k: (v.transpose(2, 3, 1, 0) if v.ndim == 4 else v) for k, v in W.items()}
        P.clear()
        P.update({k: c(v) for k, v in W.items()})
        ins = [np.ascontiguousarray(ins[0].transpose(0, 2, 3, 1))]

        def conv(x, w, s, pad):
            return tf.nn.conv2d(x, w, s, [[0, 0], [pad, pad], [pad, pad], [0, 0]])

        def bn(x, p, n):
            sc = p[n + ".weight"] * tf.math.rsqrt(p[n + ".running_var"] + 1e-5)
            return x * sc + (p[n + ".bias"] - p[n + ".running_mean"] * sc)

        def block(x, p, n, s):
            o = tf.nn.relu(bn(conv(x, p[n + ".conv1.weight"], s, 1), p, n + ".bn1"))
            o = bn(conv(o, p[n + ".conv2.weight"], 1, 1), p, n + ".bn2")
            if n + ".downsample.0.weight" in p:
                x = bn(conv(x, p[n + ".downsample.0.weight"], s, 0), p, n + ".downsample.1")
            return tf.nn.relu(o + x)

        def net(x, p):
            x = tf.nn.relu(bn(conv(x, p["conv1.weight"], 2, 3), p, "bn1"))
            x = tf.pad(x, [[0, 0], [1, 1], [1, 1], [0, 0]], constant_values=-float("inf"))
            x = tf.nn.max_pool2d(x, 3, 2, "VALID")
            for li, s in zip(range(1, 5), (1, 2, 2, 2)):
                x = block(x, p, f"layer{li}.0", s)
                x = block(x, p, f"layer{li}.1", 1)
            x = tf.reduce_mean(x, axis=(1, 2))
            return tf.matmul(x, p["fc.weight"], transpose_b=True) + p["fc.bias"]
        if train:
            return net, [c(ins[0], tf.float32)], post, W
        return (lambda x: net(x, P)), [c(ins[0])], post, W

    if workload == "decode":
        from tensorflow.compiler.tf2xla.python import xla
        x, cos, sin, pos, kc, vc = ins
        Hq, Hk, hd = 16, 4, 128
        G = Hq // Hk
        kv = tf.Variable(c(kc))
        vv = tf.Variable(c(vc))
        cs, sn = c(cos), c(sin)
        posv = tf.constant(int(pos[0]), tf.int32)

        def rms(t, w):
            tf32_ = tf.cast(t, tf.float32)
            return tf.cast(tf32_ * tf.math.rsqrt(tf.reduce_mean(tf32_ * tf32_, -1, keepdims=True) + 1e-5), t.dtype) * w

        def rot(t):
            h = t.shape[-1] // 2
            return t * cs + tf.concat([-t[..., h:], t[..., :h]], axis=-1) * sn

        def net(xx):
            Bn = xx.shape[0]
            a_ = rms(xx, P["n1.weight"])
            q = rot(tf.transpose(tf.reshape(lin(a_, P, "wq", False), (Bn, 1, Hq, hd)), (0, 2, 1, 3)))
            k = rot(tf.transpose(tf.reshape(lin(a_, P, "wk", False), (Bn, 1, Hk, hd)), (0, 2, 1, 3)))
            v = tf.transpose(tf.reshape(lin(a_, P, "wv", False), (Bn, 1, Hk, hd)), (0, 2, 1, 3))
            z = tf.constant(0, tf.int32)
            kv.assign(xla.dynamic_update_slice(kv, k, [z, z, posv, z]))
            vv.assign(xla.dynamic_update_slice(vv, v, [z, z, posv, z]))
            qg = tf.reshape(q, (Bn, Hk, G, hd))                    # query head h uses KV head h // G
            s = tf.einsum("bkgd,bknd->bkgn", qg, kv) * (1.0 / math.sqrt(hd))
            o = tf.einsum("bkgn,bknd->bkgd", tf.nn.softmax(s, axis=-1), vv)
            xx = xx + lin(tf.reshape(o, (Bn, 1, Hq * hd)), P, "wo", False)
            b = rms(xx, P["n2.weight"])
            return xx + lin(tf.nn.silu(lin(b, P, "w1", False)) * lin(b, P, "w3", False), P, "w2", False)
        return net, [c(x)], post, W

    if workload == "kvattn":
        q, k, v = (c(t) for t in ins)
        Bn = q.shape[0]

        def net(q, k, v):
            qg = tf.reshape(q, (Bn, 4, 4, 128))
            s = tf.einsum("bkgd,bknd->bkgn", qg, k) * (1.0 / math.sqrt(128))
            o = tf.einsum("bkgn,bknd->bkgd", tf.nn.softmax(s, axis=-1), v)
            return tf.reshape(o, (Bn, 16, 1, 128))
        return net, [q, k, v], post, W

    if workload == "matmul":
        return (lambda a_, b_: tf.matmul(a_, b_)), [c(ins[0]), c(ins[1])], post, W

    if workload == "attn":
        return (lambda q, k, v: attn(q, k, v, causal=True)), [c(t) for t in ins], post, W
    raise ValueError(workload)


if __name__ == "__main__":
    main()
