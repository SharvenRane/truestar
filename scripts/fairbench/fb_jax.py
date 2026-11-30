"""JAX side of the fair benchmark (runs in the WSL venv ``bench``): one (workload, config, tool,
phase) per process, reading the inputs, weights and float64 references written by fb_models.py.

    python fb_jax.py --workload mlp --cfg infer_fp32 --tool jax_jit --phase cold --data D --out J

Settings: ``jax.jit`` with XLA's defaults (autotuning on); float32 configs set
``jax_default_matmul_precision`` to "highest" (no TF32), the tf32 config to "tensorfloat32";
bf16 configs cast weights and inputs to bfloat16. Attention uses ``jax.nn.dot_product_attention``
(``implementation=None``, XLA picks; the ``jax_cudnn`` tool forces cuDNN). Data is laid out as XLA
prefers (NHWC images, [B, T, heads, dim] attention), transposed once outside every timer. Train
steps donate params and optimizer state. Timing: wall clock around the call and
``block_until_ready``, after an L2 flush, like every other framework in this benchmark.
"""

from __future__ import annotations

import time

T_PROC = time.perf_counter()

import argparse  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fb_common as C  # noqa: E402

TOOLS = {
    "mlp": ["jax_jit"], "tel": ["jax_jit"], "resnet18": ["jax_jit"], "decode": ["jax_jit"],
    "kvattn": ["jax_jit", "jax_cudnn"], "matmul": ["jax_jit"], "attn": ["jax_jit", "jax_cudnn"],
}
LR, B1, B2, EPS, WD = 1e-3, 0.9, 0.999, 1e-8, 0.01


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--tool", required=True)
    ap.add_argument("--phase", default="cold")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=C.ROUNDS)
    ap.add_argument("--calls", type=int, default=C.CALLS)
    a = ap.parse_args()
    res = {"workload": a.workload, "cfg": a.cfg, "tool": a.tool, "phase": a.phase, "framework": "jax",
           "host": C.host_info(), "env": {k: os.environ.get(k) for k in ("JAX_COMPILATION_CACHE_DIR",)}}
    t0 = time.perf_counter()
    import numpy as np
    import jax
    import jax.numpy as jnp
    res["import_s"] = time.perf_counter() - t0
    cache = os.environ.get("JAX_COMPILATION_CACHE_DIR")
    if cache:
        jax.config.update("jax_compilation_cache_dir", cache)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    prec = "tensorfloat32" if a.cfg.startswith("tf32") else "highest"
    bf = ("bf16" in a.cfg) or a.cfg.startswith(("b1_", "b8_"))
    if not bf:
        jax.config.update("jax_default_matmul_precision", prec)
    res["flags"] = {"jax_default_matmul_precision": None if bf else prec, "dtype": "bfloat16" if bf else "float32"}
    res["versions"] = {"jax": jax.__version__, "jaxlib": getattr(__import__("jaxlib"), "__version__", None)}
    try:
        if jax.devices()[0].platform != "gpu":
            raise RuntimeError(f"JAX runs on {jax.devices()[0].platform}, not the GPU")
        res["gpu"] = str(jax.devices()[0].device_kind)
        res["devices"] = [str(d) for d in jax.devices()]
        dt = jnp.bfloat16 if bf else jnp.float32
        d = dict(np.load(os.path.join(a.data, f"{a.workload}__{a.cfg}.npz")))
        W = {k[3:]: v for k, v in d.items() if k.startswith("w__")}
        ins = [d[f"in_{i}"] for i in range(10) if f"in_{i}" in d]
        dev = jax.devices()[0]

        def put(x, dtype=None):
            return jax.device_put(jnp.asarray(x, dtype=dtype if dtype is not None else (dt if x.dtype.kind == "f" else None)), dev)

        impl = "cudnn" if a.tool == "jax_cudnn" else None
        train = a.cfg.startswith("train")
        fwd, args, post = build(a.workload, a.cfg, W, ins, put, dt, impl, jnp, jax)
        out = None
        if not train:
            if a.workload == "decode":
                f = jax.jit(fwd, donate_argnums=(1, 2))
                state = {"kc": args[1], "vc": args[2]}
                rest = args[0]

                def call():
                    o, state["kc"], state["vc"] = f(rest, state["kc"], state["vc"])
                    return o
                tl = time.perf_counter()
                comp = f.lower(rest, state["kc"], state["vc"]).compile()
                res["compile_s"] = time.perf_counter() - tl
                del comp
            else:
                f = jax.jit(fwd)

                def call():
                    return f(*args)
                tl = time.perf_counter()
                f.lower(*args).compile()
                res["compile_s"] = time.perf_counter() - tl
            t1 = time.perf_counter()
            out = call()
            jax.block_until_ready(out)
            res["first_call_s"] = time.perf_counter() - t1
            res["errors"] = {"out": C.errors(np.asarray(post(out), dtype=np.float64), d["ref_out"])}
        else:
            y = put(d["target"], jnp.int32 if a.workload != "tel" else jnp.float32)
            x = args[0]
            params = {k: put(v, jnp.float32) for k, v in W.items() if k in TRAINABLE(a.workload, W)}
            consts = {k: put(v, jnp.float32) for k, v in W.items() if k not in params}

            def loss_of(p, x, y):
                out = fwd(x, {**consts, **p})
                if a.workload == "tel":
                    return jnp.mean((out - y) ** 2), out
                lp = jax.nn.log_softmax(out, axis=-1)
                return -jnp.mean(jnp.take_along_axis(lp, y[:, None], axis=-1)), out

            sgd = "sgd" in a.cfg

            def step(p, m, v, t, x, y):
                if sgd:     # torch.optim.SGD momentum: buf = g on the first step, then mom * buf + g
                    (loss, _), g = jax.value_and_grad(loss_of, has_aux=True)(p, x, y)
                    newp, newm = {}, {}
                    for k in p:
                        b = jnp.where(t == 0, g[k], 0.9 * m[k] + g[k])
                        newp[k], newm[k] = p[k] - 1e-2 * b, b
                    return newp, newm, v, t + 1, loss
                (loss, _), g = jax.value_and_grad(loss_of, has_aux=True)(p, x, y)
                t = t + 1
                c1, c2 = 1 - B1 ** t, 1 - B2 ** t
                newp, newm, newv = {}, {}, {}
                for k in p:
                    mk = B1 * m[k] + (1 - B1) * g[k]
                    vk = B2 * v[k] + (1 - B2) * g[k] * g[k]
                    pk = p[k] * (1 - LR * WD)
                    newp[k] = pk - (LR / c1) * mk / (jnp.sqrt(vk) / jnp.sqrt(c2) + EPS)
                    newm[k], newv[k] = mk, vk
                return newp, newm, newv, t, loss
            f = jax.jit(step, donate_argnums=(0, 1, 2))
            st = {"p": params, "m": {k: jnp.zeros_like(v) for k, v in params.items()},
                  "v": {k: jnp.zeros_like(v) for k, v in params.items()}, "t": jnp.zeros((), jnp.float32)}

            def call():
                st["p"], st["m"], st["v"], st["t"], loss = f(st["p"], st["m"], st["v"], st["t"], x, y)
                return loss
            tl = time.perf_counter()
            f.lower(st["p"], st["m"], st["v"], st["t"], x, y).compile()
            res["compile_s"] = time.perf_counter() - tl
            t1 = time.perf_counter()
            jax.block_until_ready(call())
            res["first_call_s"] = time.perf_counter() - t1
            res["time_to_first_result_s"] = res["compile_s"] + res["first_call_s"]
            res["process_to_first_result_s"] = time.perf_counter() - T_PROC
            # correctness probe after the timed first call, at the initial params (fresh copies),
            # so the step's own compile is not shortened by the probe's backend start up
            p0 = {k: put(W[k], jnp.float32) for k in params}
            gfn = jax.jit(jax.value_and_grad(loss_of, has_aux=True))
            (lval, outv), g = gfn(p0, x, y)
            jax.block_until_ready(g)
            errs = {"loss_abs": abs(float(lval) - float(d["ref_loss"])),
                    "loss_rel": abs(float(lval) - float(d["ref_loss"])) / abs(float(d["ref_loss"]))}
            worst, wn, l2 = 0.0, None, []
            for k, gv in g.items():
                e = C.errors(np.asarray(post_grad(a.workload, k, gv), dtype=np.float64), d["ref_grad__" + k])
                l2.append(e.get("rel_l2", float("nan")))
                if e.get("max_rel_to_max", 0) > worst:
                    worst, wn = e["max_rel_to_max"], k
            errs.update({"grad_worst_max_rel_to_max": worst, "grad_worst_param": wn,
                         "grad_median_rel_l2": float(np.median(l2)), "grads_compared": len(l2),
                         "out": C.errors(np.asarray(post(outv), dtype=np.float64), d["ref_out"])})
            res["errors"] = errs
        if "time_to_first_result_s" not in res:
            res["time_to_first_result_s"] = res["compile_s"] + res["first_call_s"]
        res.setdefault("process_to_first_result_s", time.perf_counter() - T_PROC)
        if a.phase == "warm":
            C.write_json(a.out, res)
            return
        buf = {"b": jax.device_put(jnp.zeros((32 * 1024 * 1024,), jnp.float32), dev)}
        fl = jax.jit(lambda b: b + 1.0, donate_argnums=(0,))

        def flush():
            buf["b"] = fl(buf["b"])

        def sync():
            jax.block_until_ready(buf["b"])

        last = {}

        def callx():
            last["o"] = call()

        def syncx():
            jax.block_until_ready(last.get("o"))
            jax.block_until_ready(buf["b"])
        for _ in range(C.WARMUP):
            callx()
        syncx()
        res["timing"] = C.measure(callx, syncx, flush, [os.getpid()], a.rounds, a.calls)
        try:
            ms = dev.memory_stats() or {}
            res["peak_mem_mib"] = ms.get("peak_bytes_in_use", 0) / 2 ** 20
        except Exception:   # noqa: BLE001
            pass
    except Exception as e:   # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()[-6000:]
    C.write_json(a.out, res)


def TRAINABLE(workload, W):
    if workload == "resnet18":
        return [k for k in W if not (k.endswith("running_mean") or k.endswith("running_var")
                                     or k.endswith("num_batches_tracked"))]
    return list(W)


def post_grad(workload, name, g):
    """Gradients come back in the layout the weights were given in (see build)."""
    import numpy as np
    g = np.asarray(g)
    if workload == "resnet18" and g.ndim == 4:
        return g.transpose(3, 2, 0, 1)          # HWIO -> OIHW
    return g


def build(workload, cfg, W, ins, put, dt, impl, jnp, jax):
    """(fwd, device args, post(out) -> numpy in the reference layout). fwd(x, params) for train."""
    import numpy as np
    lax = jax.lax
    train = cfg.startswith("train")

    def lin(x, p, name, bias=True):
        y = x @ p[name + ".weight"].T
        return y + p[name + ".bias"] if bias else y

    if workload == "mlp":
        P = {k: put(v) for k, v in W.items()}

        def net(x, p):
            x = jax.nn.gelu(lin(x, p, "fc1"), approximate=True)
            x = jax.nn.gelu(lin(x, p, "fc2"), approximate=True)
            return lin(x, p, "fc3")
        if train:
            return net, [put(ins[0], jnp.float32)], lambda o: np.asarray(o, np.float64)
        return (lambda x: net(x, P)), [put(ins[0])], lambda o: np.asarray(o.astype(jnp.float32), np.float64)

    if workload == "tel":
        P = {k: put(v) for k, v in W.items()}
        H = 8

        def ln(x, p, n):
            xf = x.astype(jnp.float32)
            mu = xf.mean(-1, keepdims=True)
            var = ((xf - mu) ** 2).mean(-1, keepdims=True)
            y = ((xf - mu) * lax.rsqrt(var + 1e-5)).astype(x.dtype)
            return y * p[n + ".weight"] + p[n + ".bias"]

        def net(x, p):
            Bn, T, D = x.shape
            qkv = x @ p["self_attn.in_proj_weight"].T + p["self_attn.in_proj_bias"]
            q, k, v = jnp.split(qkv, 3, axis=-1)
            sh = (Bn, T, H, D // H)
            o = jax.nn.dot_product_attention(q.reshape(sh), k.reshape(sh), v.reshape(sh), implementation=impl)
            o = o.reshape(Bn, T, D) @ p["self_attn.out_proj.weight"].T + p["self_attn.out_proj.bias"]
            x = ln(x + o, p, "norm1")
            f = jax.nn.relu(lin(x, p, "linear1"))
            return ln(x + lin(f, p, "linear2"), p, "norm2")
        if train:
            return net, [put(ins[0], jnp.float32)], lambda o: np.asarray(o, np.float64)
        return (lambda x: net(x, P)), [put(ins[0])], lambda o: np.asarray(o.astype(jnp.float32), np.float64)

    if workload == "resnet18":
        Wl = {k: (v.transpose(2, 3, 1, 0) if v.ndim == 4 else v) for k, v in W.items()}   # OIHW -> HWIO
        P = {k: put(v) for k, v in Wl.items() if not k.endswith("num_batches_tracked")}
        W.clear()
        W.update({k: v for k, v in Wl.items() if not k.endswith("num_batches_tracked")})
        dn = ("NHWC", "HWIO", "NHWC")

        def conv(x, w, s, pad):
            return lax.conv_general_dilated(x, w, (s, s), [(pad, pad), (pad, pad)], dimension_numbers=dn)

        def bn(x, p, n):
            sc = p[n + ".weight"] * lax.rsqrt(p[n + ".running_var"] + 1e-5)
            return x * sc + (p[n + ".bias"] - p[n + ".running_mean"] * sc)

        def block(x, p, n, s):
            o = jax.nn.relu(bn(conv(x, p[n + ".conv1.weight"], s, 1), p, n + ".bn1"))
            o = bn(conv(o, p[n + ".conv2.weight"], 1, 1), p, n + ".bn2")
            if n + ".downsample.0.weight" in p:
                x = bn(conv(x, p[n + ".downsample.0.weight"], s, 0), p, n + ".downsample.1")
            return jax.nn.relu(o + x)

        def net(x, p):
            x = jax.nn.relu(bn(conv(x, p["conv1.weight"], 2, 3), p, "bn1"))
            x = lax.reduce_window(x, -jnp.inf, lax.max, (1, 3, 3, 1), (1, 2, 2, 1), [(0, 0), (1, 1), (1, 1), (0, 0)])
            for li, s in zip(range(1, 5), (1, 2, 2, 2)):
                x = block(x, p, f"layer{li}.0", s)
                x = block(x, p, f"layer{li}.1", 1)
            x = x.mean(axis=(1, 2))
            return x @ p["fc.weight"].T + p["fc.bias"]
        xin = np.ascontiguousarray(ins[0].transpose(0, 2, 3, 1))
        if train:
            return net, [put(xin, jnp.float32)], lambda o: np.asarray(o, np.float64)
        return (lambda x: net(x, P)), [put(xin)], lambda o: np.asarray(o.astype(jnp.float32), np.float64)

    if workload == "decode":
        P = {k: put(v) for k, v in W.items()}
        x, cos, sin, pos, kc, vc = ins
        pos = int(pos[0])
        Hq, Hk, hd = 16, 4, 128

        def rms(x, w):
            xf = x.astype(jnp.float32)
            return (xf * lax.rsqrt((xf * xf).mean(-1, keepdims=True) + 1e-5)).astype(x.dtype) * w

        def rot(t, c, s):
            h = t.shape[-1] // 2
            return t * c + jnp.concatenate([-t[..., h:], t[..., :h]], axis=-1) * s
        c = put(cos)
        s = put(sin)

        def fwd(xx, kcache, vcache):
            Bn = xx.shape[0]
            a = rms(xx, P["n1.weight"])
            q = rot((a @ P["wq.weight"].T).reshape(Bn, 1, Hq, hd), c, s)
            k = rot((a @ P["wk.weight"].T).reshape(Bn, 1, Hk, hd), c, s)
            v = (a @ P["wv.weight"].T).reshape(Bn, 1, Hk, hd)
            kcache = lax.dynamic_update_slice(kcache, k, (0, pos, 0, 0))
            vcache = lax.dynamic_update_slice(vcache, v, (0, pos, 0, 0))
            o = jax.nn.dot_product_attention(q, kcache, vcache, implementation=impl)
            xx = xx + o.reshape(Bn, 1, Hq * hd) @ P["wo.weight"].T
            b = rms(xx, P["n2.weight"])
            return xx + (jax.nn.silu(b @ P["w1.weight"].T) * (b @ P["w3.weight"].T)) @ P["w2.weight"].T, kcache, vcache
        # caches in [B, N, heads, dim] (what dot_product_attention takes), transposed once here
        args = [put(x), put(np.ascontiguousarray(kc.transpose(0, 2, 1, 3))),
                put(np.ascontiguousarray(vc.transpose(0, 2, 1, 3)))]
        return fwd, args, lambda o: np.asarray(o.astype(jnp.float32), np.float64)

    if workload == "kvattn":
        q, k, v = ins
        args = [put(np.ascontiguousarray(q.transpose(0, 2, 1, 3))), put(np.ascontiguousarray(k.transpose(0, 2, 1, 3))),
                put(np.ascontiguousarray(v.transpose(0, 2, 1, 3)))]
        return ((lambda q, k, v: jax.nn.dot_product_attention(q, k, v, implementation=impl)), args,
                lambda o: np.asarray(o.astype(jnp.float32), np.float64).transpose(0, 2, 1, 3))

    if workload == "matmul":
        return (lambda a, b: a @ b), [put(ins[0]), put(ins[1])], \
            lambda o: np.asarray(o.astype(jnp.float32), np.float64)

    if workload == "attn":
        args = [put(np.ascontiguousarray(t.transpose(0, 2, 1, 3))) for t in ins]
        return ((lambda q, k, v: jax.nn.dot_product_attention(q, k, v, is_causal=True, implementation=impl)), args,
                lambda o: np.asarray(o.astype(jnp.float32), np.float64).transpose(0, 2, 1, 3))
    raise ValueError(workload)


if __name__ == "__main__":
    main()
