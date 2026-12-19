"""Scoring v2, group S6 (small batch / launch path), all three frameworks in one gate pass: the Truestar
contributed rows (bench_hostpath.py pipelined rows and bench_launchpath.py) and the PyTorch favoured /
JAX favoured rows of SCORING_V2.md 2.3. Unit: us per call.

    python scripts/bench_v2_s6.py --framework torch|jax|truestar --sets ts,pt,jx --out FILE.jsonl [--rows substr]
    python scripts/bench_run.py --result R.json -- scripts/bench_v2_s6.py --out R.json   # the gate pass (sets ts,pt,jx)

ts rows: Truestar and PyTorch sides from the v1 scripts' own builders (run_torch_like_ts): decode rows
  torch eager (SDPA enable_gqa), eager_graph (SDPA in a CUDA graph), compile_reduce_overhead; Truestar
  ts_graphed_static / copy / ring and ts_auto (bench_hostpath.py). hostpath mlp rows torch eager,
  eager_graph, compile_reduce_overhead, compile_max_autotune; Truestar ts_auto, ts_graphs_off and the
  graphed() side. launchpath rows torch eager, compile_reduce_overhead; Truestar ts_graphs_off,
  ts_auto_graph (bench_launchpath.py). Every Truestar output is checked bitwise against the graphs off
  call before timing. JAX sides:
  hostpath pipelined decode B{1,8} N{1024,4096}: GQA decode attention bf16, 16 query heads, 4 KV heads,
      head dim 128, one query; [B,T,N,H] layout; the same inputs every call, outputs dropped.
  hostpath pipelined mlp B{3,64}, launchpath B{1,3,64}: MLP 1024-2048x3-1000 ReLU float32 (highest).
  Per call time pipelined: G calls then one sync, G sized for about 20 ms (at most 2000), as the
  official scripts.
pt / jx rows (all three frameworks, same numpy weights and inputs):
  pt tiny_mlp B1 fp32 512x3        inference, MLP 512-512-512-512 ReLU, float32
  jx tiny_mlp B1 bf16 128-512-512-128  inference, bfloat16 weights and input
  pt optloop100 adamw mlp256 B64   100 training steps (MLP 256-512-512-10, cross entropy, AdamW) per call
  jx fori100 sgd mlp256 B64        the same with SGD momentum 0.9
  The two loop rows' torch sides: cuda_graph_100 (100 steps in one CUDA graph), eager_loop_100 (the
  eager class) and compile_reduce_overhead (forward plus loss and opt.step under torch.compile
  reduce-overhead, 100 steps per call). Truestar sides: ts_graph_step_x100 (100 calls of the graphed
  step) and ts_graph_repeat100 (CompiledTrainStep(repeat=100): the 100 steps of one call in one graph).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_v2_common as C  # noqa: E402  (Out.row writes each side's "raw" round values and its preflight)
from bench_v2_common import Out, timed, torch_sync, jax_sync  # noqa: E402

GROUP = "S6"
LR = 1e-3
MLP_DIMS = (1024, 2048, 2048, 2048, 1000)
TINY_PT = (512, 512, 512, 512)
TINY_JX = (128, 512, 512, 128)
TRAIN_DIMS = (256, 512, 512, 10)
TRAIN_B = 64
STEPS = 100
TS_REPEAT_SIDE = f"ts_graph_repeat{STEPS}"   # CompiledTrainStep(repeat=STEPS): STEPS steps in one captured graph


def mlp_weights(dims, seed):
    """torch layout [out, in] weights and biases, torch Linear default ranges, float64."""
    rng = np.random.default_rng(seed)
    ws = []
    for i in range(len(dims) - 1):
        bd = 1 / math.sqrt(dims[i])
        ws.append((rng.uniform(-bd, bd, (dims[i + 1], dims[i])), rng.uniform(-bd, bd, (dims[i + 1],))))
    return ws


def np_mlp(ws, x):
    h = x
    for i, (w, b) in enumerate(ws):
        h = h @ w.T + b
        if i < len(ws) - 1:
            h = np.maximum(h, 0)
    return h


def official_G(call, sync):
    for _ in range(3):
        o = call()
    sync(o)
    t = time.perf_counter()
    for _ in range(5):
        o = call()
    sync(o)
    est = max((time.perf_counter() - t) / 5, 1e-6)
    return int(min(2000, max(1, round(0.02 / est))))


def side_us(out, set_, row, side, build, sync, flags="", pipelined_G=True):
    try:
        call, check = build()
        G = official_G(call, sync) if pipelined_G else None
        ms, rounds, inner = timed(call, sync, inner=G)
        return out.row(set_, row, "default", side, ms=ms * 1e3, rounds=[r * 1e3 for r in rounds], inner=inner,
                       unit="us", check=check, flags=flags)
    except Exception as e:  # noqa: BLE001 (a failed side is a row; never BaseException: a gate refusal exits)
        print(traceback.format_exc()[-3000:], file=sys.stderr, flush=True)
        return out.row(set_, row, "default", side, error=f"{type(e).__name__}: {e}", unit="us", flags=flags)


def rel(a, ref):
    a = np.asarray(a, np.float64)
    return float(np.abs(a - ref).max() / max(np.abs(ref).max(), 1e-30))


def decode_np(B, N, seed=0):
    rng = np.random.default_rng(seed + 1000 * B + N)
    q = rng.standard_normal((B, 1, 16, 128)).astype(np.float32)
    k = rng.standard_normal((B, N, 4, 128)).astype(np.float32)
    v = rng.standard_normal((B, N, 4, 128)).astype(np.float32)
    return q, k, v


def decode_ref(q, k, v):
    q, k, v = (t.astype(np.float64) for t in (q, k, v))
    B, T, H, D = q.shape
    K = k.shape[2]
    qg = q.reshape(B, T, K, H // K, D)
    s = np.einsum("btkgh,bskh->bkgts", qg, k) / math.sqrt(D)
    s = s - s.max(-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(-1, keepdims=True)
    return np.einsum("bkgts,bskh->btkgh", p, v).reshape(B, T, H, D)


def bf16_round(a):
    """float32 array rounded to bfloat16 and back (so every side reads the same bf16 numbers)."""
    u = np.asarray(a, np.float32).view(np.uint32)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return u.view(np.float32)


# ============================================================================= JAX

def run_jax(out, sets, rows):
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_default_matmul_precision", "highest")

    def mlp_params(ws, dt):
        return [(jnp.asarray(w, dt), jnp.asarray(b, dt)) for w, b in ws]

    def mlp_fwd(p, x):
        h = x
        for i, (w, b) in enumerate(p):
            h = jnp.dot(h, w.T) + b
            if i < len(p) - 1:
                h = jax.nn.relu(h)
        return h

    if "ts" in sets:
        for B, N in ((1, 1024), (1, 4096), (8, 1024), (8, 4096)):
            row = f"hostpath pipelined decode B{B} N{N}"
            if rows and rows not in row:
                continue
            qn, kn, vn = (bf16_round(t) for t in decode_np(B, N))
            ref = decode_ref(qn, kn, vn)
            for side, impl in (("jit_xla", "xla"), ("jit_cudnn", "cudnn"), ("jit_einsum", "einsum")):
                def build(impl=impl):
                    q, k, v = (jnp.asarray(t, jnp.bfloat16) for t in (qn, kn, vn))
                    if impl == "einsum":
                        def f(q, k, v):
                            Bq, T, H, D = q.shape
                            K = k.shape[2]
                            s = jnp.einsum("btkgh,bskh->bkgts", q.reshape(Bq, T, K, H // K, D), k,
                                           preferred_element_type=jnp.float32) / math.sqrt(D)
                            p = jax.nn.softmax(s, -1).astype(jnp.bfloat16)
                            return jnp.einsum("bkgts,bskh->btkgh", p, v).reshape(Bq, T, H, D)
                    else:
                        def f(q, k, v):
                            return jax.nn.dot_product_attention(q, k, v, implementation=impl)
                    jf = jax.jit(f)
                    err = rel(np.asarray(jf(q, k, v).astype(jnp.float32)), ref)
                    return (lambda: jf(q, k, v)), {"rel_err_vs_f64": err}
                side_us(out, "ts", row, side, build, jax_sync,
                        flags=f"jax.jit, bf16 [B,T,N,H], implementation={impl}, same inputs every call")
        ws = mlp_weights(MLP_DIMS, 0)
        for kind, batches in (("hostpath pipelined mlp", (3, 64)), ("launchpath", (1, 3, 64))):
            for B in batches:
                row = f"{kind} B{B}"
                if rows and rows not in row:
                    continue
                xn = np.random.default_rng(B).standard_normal((B, 1024)).astype(np.float32)
                ref = np_mlp(ws, xn.astype(np.float64))
                for side in ("jit", "jit_aot"):
                    def build(side=side, xn=xn, ref=ref):
                        p = mlp_params(ws, jnp.float32)
                        x = jnp.asarray(xn)
                        jf = jax.jit(mlp_fwd)
                        if side == "jit_aot":
                            jf = jf.lower(p, x).compile()
                        err = rel(np.asarray(jf(p, x)), ref)
                        return (lambda: jf(p, x)), {"rel_err_vs_f64": err}
                    side_us(out, "ts", row, side, build, jax_sync,
                            flags=f"{side}, float32, jax_default_matmul_precision=highest, params passed as args")
    for set_, row, kind in ROWS_PJ:
        if set_ not in sets or (rows and rows not in row):
            continue
        if kind in ("tiny_pt", "tiny_jx"):
            dims, dt = (TINY_PT, jnp.float32) if kind == "tiny_pt" else (TINY_JX, jnp.bfloat16)
            ws = mlp_weights(dims, 5)
            xn = np.random.default_rng(6).standard_normal((1, dims[0])).astype(np.float32)
            ref = np_mlp(ws, xn.astype(np.float64))
            for side in ("jit", "jit_aot"):
                def build(side=side, ws=ws, xn=xn, ref=ref, dt=dt):
                    p = mlp_params(ws, dt)
                    x = jnp.asarray(xn, dt)
                    jf = jax.jit(mlp_fwd)
                    if side == "jit_aot":
                        jf = jf.lower(p, x).compile()
                    err = rel(np.asarray(jf(p, x).astype(jnp.float32)), ref)
                    return (lambda: jf(p, x)), {"rel_err_vs_f64": err}
                side_us(out, set_, row, side, build, jax_sync, flags=f"{side}, {dt.__name__ if hasattr(dt,'__name__') else dt}")
        else:
            opt = "adamw" if kind == "loop_adamw" else "sgd"

            def build(opt=opt):
                ws = mlp_weights(TRAIN_DIMS, 7)
                p = [(jnp.asarray(w, jnp.float32), jnp.asarray(b, jnp.float32)) for w, b in ws]
                rng = np.random.default_rng(8)
                x = jnp.asarray(rng.standard_normal((TRAIN_B, TRAIN_DIMS[0])).astype(np.float32))
                y = jnp.asarray(rng.integers(0, TRAIN_DIMS[-1], (TRAIN_B,)).astype(np.int32))

                def lossf(p):
                    o = mlp_fwd(p, x)
                    lse = jax.nn.logsumexp(o, -1)
                    return (lse - jnp.take_along_axis(o, y[:, None], -1)[:, 0]).mean()

                def one(i, c):
                    p, s, t, _ = c
                    t = t + 1
                    l, g = jax.value_and_grad(lossf)(p)
                    if opt == "sgd":
                        buf = jax.tree.map(lambda b, gg: 0.9 * b + gg, s, g)
                        p = jax.tree.map(lambda a, b: a - LR * b, p, buf)
                        return p, buf, t, l
                    m, v = s
                    m = jax.tree.map(lambda a, gg: 0.9 * a + 0.1 * gg, m, g)
                    v = jax.tree.map(lambda a, gg: 0.999 * a + 0.001 * gg * gg, v, g)
                    tf = t.astype(jnp.float32)
                    bc1, bc2 = 1 - 0.9 ** tf, 1 - 0.999 ** tf
                    p = jax.tree.map(lambda a, mm, vv: a * (1 - LR * 0.01) - (LR / bc1) * mm / (jnp.sqrt(vv) / jnp.sqrt(bc2) + 1e-8),
                                     p, m, v)
                    return p, (m, v), t, l

                def loop(c):
                    return jax.lax.fori_loop(0, STEPS, one, c)
                jl = jax.jit(loop, donate_argnums=(0,))
                z = jax.tree.map(jnp.zeros_like, p)
                s = z if opt == "sgd" else (z, jax.tree.map(jnp.zeros_like, p))
                st = [(p, s, jnp.asarray(0, jnp.int32), jnp.asarray(0.0, jnp.float32))]
                l0 = float(lossf(p))

                def call():
                    st[0] = jl(st[0])
                    return st[0]
                l100 = float(call()[3])
                return call, {"loss0": l0, "loss_step100": l100}
            side_us(out, set_, row, "jit_fori_loop", build, jax_sync, pipelined_G=False,
                    flags=f"one jax.jit with lax.fori_loop over {STEPS} steps, donate_argnums=(0,), float32 highest, {opt}")


ROWS_PJ = [
    ("pt", "pt tiny_mlp B1 fp32 512x3", "tiny_pt"),
    ("pt", f"pt optloop{STEPS} adamw cuda_graph mlp256 B{TRAIN_B}", "loop_adamw"),
    ("jx", "jx tiny_mlp B1 bf16 jit_dispatch 128-512-512-128", "tiny_jx"),
    ("jx", f"jx fori{STEPS} sgd mlp256 B{TRAIN_B}", "loop_sgd"),
]


# ============================================================================= torch and truestar (ts)

def _check_equal(f, want, n=6):
    """A Truestar side's output must equal the graphs off call bit for bit, call after call."""
    import torch
    for _ in range(n):
        o = f()
        assert torch.equal(o[0], want), "not bitwise the graphs off call"


def run_torch_like_ts(out, rows, fw):
    """The ts rows' Truestar and PyTorch sides, built by the v1 scripts' own case builders
    (bench_hostpath.py: decode_program, decode_inputs, graphed_variants, torch_graph, small_mlp;
    bench_launchpath.py: small_mlp), timed here pipelined like the JAX side (G calls, one sync)."""
    import copy as _copy
    import torch
    import torch.nn.functional as F
    import bench_hostpath as H
    import bench_launchpath as LP
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for B, N in ((1, 1024), (1, 4096), (8, 1024), (8, 4096)):
        row = f"hostpath pipelined decode B{B} N{N}"
        if rows and rows not in row:
            continue
        H._fresh_compile()
        ins = H.decode_inputs(B, N)
        ref = F.scaled_dot_product_attention(*[t.double() for t in ins], enable_gqa=True)

        def err(o, ref=ref):
            return float((o.double() - ref).abs().max() / ref.abs().max())
        if fw == "torch":
            def sd(ins=ins):
                return F.scaled_dot_product_attention(*ins, enable_gqa=True)
            for side in ("eager", "eager_graph", "compile_reduce_overhead"):
                def build(side=side, sd=sd, ins=ins, err=err):
                    if side == "eager":
                        f = sd
                    elif side == "eager_graph":
                        f = H.torch_graph(sd)
                    else:
                        cs = torch.compile(lambda a, b, c: F.scaled_dot_product_attention(a, b, c, enable_gqa=True),
                                           mode="reduce-overhead")
                        for _ in range(4):
                            cs(*ins)
                        f = lambda: cs(*ins)  # noqa: E731
                    return f, {"rel_err_vs_f64": err(sd())}
                side_us(out, "ts", row, side, build, torch_sync,
                        flags=f"bench_hostpath decode: SDPA enable_gqa bf16 [B,H,T,D], {side}, same inputs every call")
                torch._dynamo.reset()
        else:
            cache = {}

            def ts_parts(B=B, N=N, ins=ins, cache=cache):
                if not cache:
                    from truestar.compiler import compile_program
                    cp = compile_program(H.decode_program(B, N), "cuda", "bfloat16")
                    off = compile_program(H.decode_program(B, N), "cuda", "bfloat16", graphs="off")
                    want = off(ins)[0].clone()
                    cache.update(cp=cp, want=want, gps=H.graphed_variants(cp, ins, want))
                return cache
            for side in ("ts_graphed_static", "ts_graphed_copy", "ts_graphed_ring", "ts_auto"):
                def build(side=side, ins=ins, err=err, ts_parts=ts_parts):
                    p = ts_parts()
                    if side == "ts_auto":
                        f = lambda: p["cp"](ins)  # noqa: E731
                    else:
                        gp = p["gps"][side[len("ts_graphed_"):]]     # KeyError: a tree without that mode
                        f = lambda: gp(ins)  # noqa: E731
                    _check_equal(f, p["want"])
                    return f, {"rel_err_vs_f64": err(p["want"]), "bitwise_vs_graphs_off": True}
                side_us(out, "ts", row, side, build, torch_sync,
                        flags=f"bench_hostpath decode: compile_program(cuda, bfloat16), {side}, same inputs every call")
            cache.clear()
        torch.cuda.empty_cache()
    for kind, batches, mk in (("hostpath pipelined mlp", (3, 64), H.small_mlp), ("launchpath", (1, 3, 64), LP.small_mlp)):
        m = mk()
        m64 = _copy.deepcopy(m).double()
        prog = None
        for Bt in batches:
            row = f"{kind} B{Bt}"
            if rows and rows not in row:
                continue
            H._fresh_compile()
            x = torch.randn(Bt, 1024, device="cuda")
            with torch.no_grad():
                ref = m64.cuda()(x.double())
                m64.cpu()

            def err(o, ref=ref):
                return float((o.double() - ref).abs().max() / ref.abs().max())
            src = "bench_hostpath" if kind.startswith("hostpath") else "bench_launchpath"
            if fw == "torch":
                eager = _copy.deepcopy(m).float().cuda().eval()
                tsides = ["eager", "compile_reduce_overhead"]
                if kind.startswith("hostpath"):
                    tsides[1:1] = ["eager_graph"]
                    tsides.append("compile_max_autotune")
                for side in tsides:
                    def build(side=side, eager=eager, x=x, err=err):
                        def eag():
                            with torch.no_grad():
                                return eager(x)
                        if side == "eager":
                            f = eag
                        elif side == "eager_graph":
                            f = H.torch_graph(eag)
                        else:
                            c = torch.compile(_copy.deepcopy(eager), mode=side[len("compile_"):].replace("_", "-"))

                            def f():
                                with torch.no_grad():
                                    return c(x)
                            for _ in range(5):
                                f()
                        return f, {"rel_err_vs_f64": err(f() if side.startswith("compile") else eag())}
                    side_us(out, "ts", row, side, build, torch_sync,
                            flags=f"{src} mlp: MLP 1024-2048x3-1000 ReLU float32, {side}, tf32 off")
                    torch._dynamo.reset()
            else:
                from truestar import ir
                from truestar.compiler import compile_program
                if prog is None:
                    prog = ir.import_module(m64, (torch.randn(2, 1024, dtype=torch.float64),),
                                            dynamic_shapes=({0: torch.export.Dim("B", min=1, max=512)},))
                cp = compile_program(prog, "cuda", "float32")
                off = compile_program(prog, "cuda", "float32", graphs="off")
                want = off([x])[0].clone()
                if kind.startswith("hostpath"):
                    gp = cp.graphed()
                    gname = "ts_graphed_ring" if getattr(gp, "outputs", "") == "ring" else "ts_graphed_copy"
                    tss = {"ts_auto": lambda: cp([x]), "ts_graphs_off": lambda: off([x]), gname: lambda: gp([x])}
                else:
                    tss = {"ts_graphs_off": lambda: off([x]), "ts_auto_graph": lambda: cp([x])}
                for side, f in tss.items():
                    def build(f=f, want=want, err=err):
                        _check_equal(f, want)
                        return f, {"rel_err_vs_f64": err(want), "bitwise_vs_graphs_off": True}
                    side_us(out, "ts", row, side, build, torch_sync,
                            flags=f"{src} mlp: compile_program(cuda, float32), {side}")
                del cp, off, tss
            torch.cuda.empty_cache()


# ============================================================================= torch and truestar (pt/jx)

def torch_mlp(dims, ws, dtype):
    import torch
    layers = []
    for i, (w, b) in enumerate(ws):
        lin = torch.nn.Linear(dims[i], dims[i + 1])
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(w))
            lin.bias.copy_(torch.from_numpy(b))
        layers.append(lin)
        if i < len(ws) - 1:
            layers.append(torch.nn.ReLU())
    return torch.nn.Sequential(*layers).to(dtype)


def graph_of(fn):
    import torch
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        o = fn()
    return g, o


def run_torch_like(out, sets, rows, fw):
    import torch
    import torch.nn.functional as F
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if "ts" in sets:
        run_torch_like_ts(out, rows, fw)
    for set_, row, kind in ROWS_PJ:
        if set_ not in sets or (rows and rows not in row):
            continue
        if kind in ("tiny_pt", "tiny_jx"):
            dims, dt, dts = (TINY_PT, torch.float32, "float32") if kind == "tiny_pt" else (TINY_JX, torch.bfloat16, "bfloat16")
            ws = mlp_weights(dims, 5)
            xn = np.random.default_rng(6).standard_normal((1, dims[0])).astype(np.float32)
            ref = np_mlp(ws, xn.astype(np.float64))
            if fw == "torch":
                for side in ("eager", "eager_graph", "compile_reduce_overhead"):
                    def build(side=side, dims=dims, ws=ws, xn=xn, ref=ref, dt=dt):
                        m = torch_mlp(dims, ws, dt).cuda().eval()
                        x = torch.from_numpy(xn).to("cuda", dt)

                        def eag():
                            with torch.no_grad():
                                return m(x)
                        if side == "eager":
                            f = eag
                        elif side == "eager_graph":
                            g, _o = graph_of(eag)
                            f = g.replay
                        else:
                            c = torch.compile(m, mode="reduce-overhead")

                            def f():
                                with torch.no_grad():
                                    return c(x)
                            for _ in range(4):
                                f()
                        err = rel(eag().double().cpu().numpy(), ref)
                        return f, {"rel_err_vs_f64": err}
                    side_us(out, set_, row, side, build, torch_sync, flags=f"{side}, {dts}, tf32 off")
                    torch._dynamo.reset()
            else:
                for side in ("ts_auto_graph", "ts_graphed"):
                    def build(side=side, dims=dims, ws=ws, xn=xn, ref=ref, dt=dt, dts=dts):
                        from truestar import ir
                        from truestar.compiler import compile_program
                        m64 = torch_mlp(dims, ws, torch.float64).eval()
                        prog = ir.import_module(m64, (torch.zeros(1, dims[0], dtype=torch.float64),))
                        cp = compile_program(prog, "cuda", dts)
                        x = torch.from_numpy(xn).to("cuda", dt)
                        want = cp([x])[0].clone()
                        if side == "ts_graphed":
                            gp = cp.graphed()
                            for _ in range(8):
                                assert torch.equal(gp([x])[0], want)
                            f = lambda: gp([x])  # noqa: E731
                        else:
                            for _ in range(6):
                                assert torch.equal(cp([x])[0], want)
                            f = lambda: cp([x])  # noqa: E731
                        return f, {"rel_err_vs_f64": rel(want.double().cpu().numpy(), ref)}
                    side_us(out, set_, row, side, build, torch_sync, flags=f"compile_program(cuda, {dts}), {side}")
        else:
            opt_kind = "adamw" if kind == "loop_adamw" else "sgd"
            ws = mlp_weights(TRAIN_DIMS, 7)
            rng = np.random.default_rng(8)
            xn = rng.standard_normal((TRAIN_B, TRAIN_DIMS[0])).astype(np.float32)
            yn = rng.integers(0, TRAIN_DIMS[-1], (TRAIN_B,)).astype(np.int64)
            if fw == "torch":
                for side in ("cuda_graph_100", "eager_loop_100"):
                    def build(side=side, opt_kind=opt_kind):
                        m = torch_mlp(TRAIN_DIMS, ws, torch.float32).cuda()
                        x, y = torch.from_numpy(xn).cuda(), torch.from_numpy(yn).cuda()
                        l0 = float(F.cross_entropy(m(x), y))
                        cap = side == "cuda_graph_100"
                        opt = (torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01, fused=True, capturable=cap)
                               if opt_kind == "adamw" else torch.optim.SGD(m.parameters(), lr=LR, momentum=0.9, fused=True))

                        def one():
                            opt.zero_grad(set_to_none=True)
                            loss = F.cross_entropy(m(x), y)
                            loss.backward()
                            opt.step()
                            return loss

                        def hundred():
                            loss = None
                            for _ in range(STEPS):
                                loss = one()
                            return loss
                        if not cap:
                            l100 = float(hundred())
                            return hundred, {"loss0": l0, "loss_step100": l100,
                                             "note": "first 100 eager steps; warm steps then run"}
                        # warm steps (optimizer state, cuBLAS picks) on a side stream, then capture 100 steps
                        s = torch.cuda.Stream()
                        s.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(s):
                            for _ in range(3):
                                one()
                        torch.cuda.current_stream().wait_stream(s)
                        g = torch.cuda.CUDAGraph()
                        opt.zero_grad(set_to_none=True)
                        with torch.cuda.graph(g):
                            static_loss = hundred()
                        g.replay()
                        torch.cuda.synchronize()
                        return g.replay, {"loss0": l0, "loss_after_3_warm_plus_100": float(static_loss),
                                          "note": "graph holds 100 steps; 3 warm steps ran before capture"}
                    side_us(out, set_, row, side, build, torch_sync, pipelined_G=False,
                            flags=f"{opt_kind} fused=True" + (" capturable=True" if opt_kind == "adamw" and side.startswith("cuda") else "")
                                  + f", {side}, float32 tf32 off")

                def build_ro(opt_kind=opt_kind):
                    """compile_reduce_overhead: forward plus loss and the optimizer step each under
                    torch.compile(mode="reduce-overhead") (CUDA graph trees replay the compiled forward,
                    backward and step), 100 steps per timed call, as the other sides."""
                    m = torch_mlp(TRAIN_DIMS, ws, torch.float32).cuda()
                    x, y = torch.from_numpy(xn).cuda(), torch.from_numpy(yn).cuda()
                    l0 = float(F.cross_entropy(m(x), y))
                    opt = (torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01, fused=True)
                           if opt_kind == "adamw" else torch.optim.SGD(m.parameters(), lr=LR, momentum=0.9, fused=True))
                    fwd = torch.compile(lambda: F.cross_entropy(m(x), y), mode="reduce-overhead")
                    ostep = torch.compile(opt.step, mode="reduce-overhead")

                    def one():
                        torch.compiler.cudagraph_mark_step_begin()
                        loss = fwd()
                        loss.backward()
                        ostep()
                        opt.zero_grad(set_to_none=True)
                        return loss

                    def hundred():
                        loss = None
                        for _ in range(STEPS):
                            loss = one()
                        return loss
                    l100 = float(hundred())     # compiles and records the graphs; read before the next step
                    return hundred, {"loss0": l0, "loss_step100": l100,
                                     "note": "first 100 compiled steps (compile and graph recording); warm steps then run"}
                side_us(out, set_, row, "compile_reduce_overhead", build_ro, torch_sync, pipelined_G=False,
                        flags=f"{opt_kind} fused=True, forward+loss and opt.step under torch.compile "
                              f"mode=reduce-overhead, {STEPS} steps per call, float32 tf32 off")
                torch._dynamo.reset()
            else:
                def build(opt_kind=opt_kind):
                    from truestar import ir, train as T
                    from truestar.train.compiled import CompiledTrainStep
                    m = torch_mlp(TRAIN_DIMS, ws, torch.float32)
                    x, y = torch.from_numpy(xn).cuda(), torch.from_numpy(yn).cuda()
                    prog = ir.import_module(m.eval(), (torch.from_numpy(xn),))
                    o = T.AdamW(LR, weight_decay=0.01) if opt_kind == "adamw" else T.SGD(LR, momentum=0.9)
                    step = T.build_train_step(prog, T.CrossEntropy(), o, params=m)
                    cs = CompiledTrainStep(step, "cuda", graph=True)
                    l0 = float(cs(x, y, lr=LR)[0])

                    def hundred():
                        loss = None
                        for _ in range(STEPS):
                            loss = cs(x, y, lr=LR)[0]
                        return loss
                    l100 = float(hundred())
                    return hundred, {"loss0": l0, "loss_step101": l100}
                side_us(out, set_, row, "ts_graph_step_x100", build, torch_sync, pipelined_G=False,
                        flags=f"CompiledTrainStep(graph=True) float32, {opt_kind}, {STEPS} calls per timed call")

                def build_rep(opt_kind=opt_kind):
                    """CompiledTrainStep(repeat=STEPS): the STEPS steps of one call recorded in one CUDA
                    graph, every step reading the same x and y (as the torch cuda_graph_100 and the JAX
                    fori_loop sides do). The loss after the first call is checked against a plain
                    repeat=1 step run STEPS times on fresh parameters: the same bits."""
                    from truestar import ir, train as T
                    from truestar.train.compiled import CompiledTrainStep
                    x, y = torch.from_numpy(xn).cuda(), torch.from_numpy(yn).cuda()

                    def make():
                        m = torch_mlp(TRAIN_DIMS, ws, torch.float32)
                        prog = ir.import_module(m.eval(), (torch.from_numpy(xn),))
                        o = T.AdamW(LR, weight_decay=0.01) if opt_kind == "adamw" else T.SGD(LR, momentum=0.9)
                        return T.build_train_step(prog, T.CrossEntropy(), o, params=m)
                    one = CompiledTrainStep(make(), "cuda", graph=False)
                    l0 = None
                    for _ in range(STEPS):
                        lo = one(x, y, lr=LR)[0]
                        l0 = float(lo) if l0 is None else l0
                    plain = float(lo)
                    del one
                    cs = CompiledTrainStep(make(), "cuda", graph=True, repeat=STEPS)

                    def hundred():
                        return cs(x, y, lr=LR)[0]
                    l100 = float(hundred())
                    if np.float32(l100).tobytes() != np.float32(plain).tobytes():
                        raise RuntimeError(f"repeat={STEPS} loss {l100!r} differs from {STEPS} plain steps {plain!r}")
                    return hundred, {"loss0": l0, "loss_step100": l100, "loss_step100_plain": plain}
                side_us(out, set_, row, TS_REPEAT_SIDE, build_rep, torch_sync, pipelined_G=False,
                        flags=f"CompiledTrainStep(graph=True, repeat={STEPS}) float32, {opt_kind}, one call "
                              f"({STEPS} steps in one captured graph) per timed call")


def with_default_sets(argv, sets="ts,pt,jx"):
    """The gate pass of S6 runs every set (ts rows now carry all three frameworks) unless --sets says
    otherwise."""
    if any(a == "--sets" or a.startswith("--sets=") for a in argv):
        return list(argv)
    return ["--sets", sets] + list(argv)


def main():
    if C.orchestrating(sys.argv):     # the gate pass: every framework, one result file
        sys.exit(C.orchestrate(os.path.abspath(__file__), with_default_sets(sys.argv[1:])))
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", choices=["torch", "jax", "truestar"], required=True)
    ap.add_argument("--sets", default="ts,pt,jx")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="")
    a = ap.parse_args()
    out = Out(a.out, GROUP, a.framework)
    sets = a.sets.split(",")
    if a.framework == "jax":
        run_jax(out, sets, a.rows)
    else:
        run_torch_like(out, sets, a.rows, a.framework)


if __name__ == "__main__":
    main()
