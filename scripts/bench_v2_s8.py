"""S8 routed MoE rows for scoring v2 (three framework gate bench; scripts/bench_v2_common.py).

    python scripts/bench_v2_s8.py --framework torch|jax|truestar --sets ts,pt,jx --out FILE.jsonl [--rows substr]
    python scripts/bench_run.py --result X.json -- scripts/bench_v2_s8.py --sets ts,pt,jx --out X.json   (gate pass)

One routed MoE block (transformers MixtralSparseMoeBlock and Qwen3MoeSparseMoeBlock math): router linear (no
bias), float32 softmax, top k, renormalised (Mixtral always, Qwen3 norm_topk_prob=True, Qwen3 casts the
weights back to the operand dtype), experts SiLU(x Wg) * (x Wu) then Wd, weighted sum over the k picks.
Shapes: Mixtral E 8 k 2 H 1024 I 3584; Qwen3 E 64 k 8 H 2048 I 768. Input [T, H] (the transformers block
reads [1, T, H]), weights randn / sqrt(fan_in), cotangent randn / sqrt(T), all numpy with fixed seeds, so
every framework of a row reads the same values. "forward" = the block output; "train" = forward plus the
gradient of x and of every parameter for the fixed cotangent.

Sets (every row runs for all three frameworks):
* ts: the 24 rows of scripts/moe_routed_bench.py (12 shapes: T 512, 2048, 8192; bfloat16 and float32;
  forward and train each).
* pt (PyTorch favoured): bfloat16, T 4096 and 16384.
* jx (JAX favoured): bfloat16, T 1024 and 3072.

Sides:
* Truestar (built with scripts/moe_routed_bench.py): ``ts_compiled`` (ir.import_module of the block,
  compile_program, CUDA graphs on), ``ts_kernel`` (the block with truestar.moe.routed_experts); float32
  rows add ``ts_kernel_segments_cublas`` (the per expert cuBLAS form) and ``ts_kernel_tf32``.
* PyTorch, every class of REQUIRED["moe"]: ``hf_eager`` (eager: the transformers block as it runs by
  default), ``hf_grouped_mm`` (the block with experts_implementation="grouped_mm") and
  ``grouped_mm_eager`` (a routed MoE on torch._grouped_mm) for grouped_mm, and ``compile_max_autotune``:
  torch.compile mode "max-autotune" of the routed torch._grouped_mm MoE, chosen the way
  moe_routed_bench.compiled_side chooses (mode "max-autotune" with its CUDA graphs, then the same with
  cudagraph_mark_step_begin before every call, then "max-autotune-no-cudagraphs"; each must match the
  eager block on 8 calls); the row's notes name the mode that runs and why the others were rejected. If
  no mode of the routed form works, the same choice runs on the transformers block. float32 rows add
  ``hf_eager_tf32``.
  On sm_89 (L40S) the CUDA graph modes fail: Inductor's Triton grouped GEMM template needs compute
  capability 9.0 (torch/_inductor/kernel/mm_grouped.py has_grouped_mm_triton_support), so the compiled
  graph calls ATen's _grouped_mm, whose fallback there reads the group offsets on the host: "Cannot copy
  between CPU and CUDA tensors during CUDA graph capture". That is a property of the stack, so the side is
  the no CUDA graph mode there (as moe_routed_bench.py's hf_compile), named in the notes, not an error.
* JAX: ``jit`` (jax.lax.ragged_dot routed MoE) and ``jit_dense_gated`` (all experts, top k gate weighted
  einsum: the same output); float32 rows time both under precision "highest" and under "tensorfloat32"
  (``jit_tf32``, ``jit_tf32_dense_gated``). The JAX child takes XLA_PYTHON_CLIENT_MEM_FRACTION 0.95 (JAX
  alone on the GPU in its own process; the default 0.75 pool left a quarter of the card unused), unless
  the caller set it (bench_v2_common.jax_memory_env). Every framework child runs its short rows in one
  process and each long row (T 4096 and above) in a process of its own (bench_v2_common
  row_process_commands), so a long row starts on a fresh allocator. On sm_89 ragged_dot lowers to one dense GEMM per group over all rows (it gathers an
  [E, T*k, H] input: 32 GiB for Qwen3 T8192 float32), so the largest Qwen3 rows can still run out of
  memory: that is JAX's own limit and stays an error row.

Checks: forward against the transformers eager block row by row (moe_routed_bench's rule: at most 10% of
the tokens may take other experts on near ties, the others within 5e-2 of the largest value), training
dx the same way; JAX against a float64 numpy block on its own routes at the smallest T of a set.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_v2_common as C  # noqa: E402  (Out.row writes each side's "raw" round values and its preflight)

FAMILIES = {"mixtral": (8, 2, 1024, 3584), "qwen3": (64, 8, 2048, 768)}   # E, k, H, I
JAX_MEM_FRACTION = C.JAX_MEM_FRACTION
LONG_T = 4096     # the rows whose working set nears the card; each runs in its own process
COMPILE_MODES = ("max-autotune", "max-autotune + cudagraph_mark_step_begin", "max-autotune-no-cudagraphs")

# ----------------------------------------------------------------------------- row lists


def ts_rows():
    out = []
    for dt in ("bfloat16", "float32"):
        for fam in ("mixtral", "qwen3"):
            for T in (512, 2048, 8192):
                out.append(("ts", fam, T, dt, f"{fam} T{T} {dt}"))
    return out


def set_rows(set_):
    Ts = (4096, 16384) if set_ == "pt" else (1024, 3072)
    return [(set_, fam, T, "bfloat16", f"moe_{set_} {fam} T{T} bfloat16") for fam in ("mixtral", "qwen3") for T in Ts]


def all_rows(sets):
    rows = ts_rows() if "ts" in sets else []
    for s in ("pt", "jx"):
        if s in sets:
            rows += set_rows(s)
    return rows


def selected(rows, rows_filter, span=None, row_key=None):
    """The rows one process takes: the ``--rows`` filter, then its ``--span`` / ``--row-key`` (the key of
    a row is its label)."""
    return [r for r in rows if (not rows_filter or rows_filter in r[4])
            and C.row_wanted(span, row_key, r[4], r[2] >= LONG_T)]


def framework_commands(python, script, framework, sets, out, rows=""):
    """Every process of one framework child: the short rows in one, then one per long row; the same split
    for every framework."""
    base = [python, script, "--framework", framework, "--sets", ",".join(sorted(sets)), "--out", out]
    base += ["--rows", rows] if rows else []
    plan = selected(all_rows(sets), rows)
    return C.row_process_commands(base, [r[4] for r in plan if r[2] >= LONG_T],
                                  short=any(r[2] < LONG_T for r in plan))


# ----------------------------------------------------------------------------- inputs (numpy, shared)

_W = {}


def np_weights(fam):
    """float32 numpy weights in transformers' layout: router [E,H], gate_up [E,2I,H], down [E,H,I]."""
    if fam not in _W:
        E, k, H, I = FAMILIES[fam]
        rng = np.random.default_rng(0)
        wr = rng.standard_normal((E, H), dtype=np.float32) / np.float32(H ** 0.5)
        gu = rng.standard_normal((E, 2 * I, H), dtype=np.float32) / np.float32(H ** 0.5)
        dn = rng.standard_normal((E, H, I), dtype=np.float32) / np.float32(I ** 0.5)
        _W.clear()
        _W[fam] = (wr, gu, dn)
    return _W[fam]


def np_inputs(T, H):
    rng = np.random.default_rng(1000 + T)
    x = rng.standard_normal((T, H), dtype=np.float32)
    cot = rng.standard_normal((T, H), dtype=np.float32) / np.float32(T ** 0.5)
    return x, cot


def ref_f64(x, wr, gu, dn, k, fam, idx=None):
    """float64 forward. idx: the routes to use ([T,k]); None picks float64's own. Returns (out, idx64)."""
    x = x.astype(np.float64)
    logits = x @ wr.astype(np.float64).T
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    idx64 = np.argsort(-p, axis=-1, kind="stable")[:, :k]
    use = idx64 if idx is None else idx
    v = np.take_along_axis(p, use, -1)
    v /= v.sum(-1, keepdims=True)
    out = np.zeros_like(x)
    I = dn.shape[-1]
    for e in range(wr.shape[0]):
        t, j = np.nonzero(use == e)
        if len(t) == 0:
            continue
        h = x[t] @ gu[e].astype(np.float64).T
        g, u = h[:, :I], h[:, I:]
        a = g / (1 + np.exp(-g)) * u
        out[t] += (a @ dn[e].astype(np.float64).T) * v[t, j][:, None]
    return out, idx64


def row_err(got, ref):
    """max over tokens of the row max error / max |ref|."""
    d = np.abs(np.asarray(got, np.float64) - ref).max(-1) / max(np.abs(ref).max(), 1e-300)
    return float(d.max())


def jax_env():
    """The JAX child's memory pool: XLA_PYTHON_CLIENT_MEM_FRACTION JAX_MEM_FRACTION unless set by the
    caller. Returns the value in force (set before jax is imported)."""
    return C.jax_memory_env(JAX_MEM_FRACTION)


# ----------------------------------------------------------------------------- JAX


def run_jax(out, sets, rows_filter, span=None, row_key=None):
    memfrac = jax_env()
    proc = C.LONG_ROW_NOTE if row_key else (C.SHORT_ROWS_NOTE if span == "short" else "one process for every row")
    memfl = "; ".join(f"{k}={v}" for k, v in C.jax_memory_flags().items() if k != "XLA_PYTHON_CLIENT_MEM_FRACTION")
    import jax
    import jax.numpy as jnp
    from jax import lax
    C.jax_on_gpu(jax)      # a CPU fallback writes no JAX row

    def make(fam, T, jdt, mode="ragged"):
        E, k, H, I = FAMILIES[fam]

        def router(x, wr):
            logits = jnp.dot(x, wr.T)
            probs = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
            vals, idx = lax.top_k(probs, k)
            vals = vals / vals.sum(-1, keepdims=True)
            if fam == "qwen3":
                vals = vals.astype(jdt)
            return vals, idx

        def fwd(x, wr, w1, w2):
            vals, idx = router(x, wr)
            e = idx.reshape(-1)
            order = jnp.argsort(e, stable=True)                      # pairs sorted by expert
            inv = jnp.zeros_like(order).at[order].set(jnp.arange(order.shape[0], dtype=order.dtype))
            gs = jnp.bincount(e, length=E).astype(jnp.int32)
            xs = x[order // k]
            h = lax.ragged_dot(xs, w1, gs)                            # [T*k, 2I]
            g, u = jnp.split(h, 2, axis=-1)
            y = lax.ragged_dot(jax.nn.silu(g) * u, w2, gs)            # [T*k, H]
            y = y[inv].reshape(T, k, H)
            return (y.astype(jnp.float32) * vals.astype(jnp.float32)[..., None]).sum(1).astype(jdt)

        def fwd_dense(x, wr, w1, w2):
            # every expert on every token, weighted by the (zero outside the top k) routing weights:
            # the same output as the routed form, E / k times its expert FLOPs, plain batched GEMMs
            vals, idx = router(x, wr)
            gates = jnp.zeros((T, E), vals.dtype).at[jnp.arange(T)[:, None], idx].set(vals)
            h = jnp.einsum("th,ehf->etf", x, w1)
            g, u = jnp.split(h, 2, axis=-1)
            y = jnp.einsum("etf,efh->eth", jax.nn.silu(g) * u, w2)
            return jnp.einsum("eth,te->th", y, gates.astype(jdt), preferred_element_type=jnp.float32).astype(jdt)

        if mode == "dense":
            fwd = fwd_dense  # noqa: F811

        def train(x, wr, w1, w2, cot):
            o, vjp = jax.vjp(fwd, x, wr, w1, w2)
            return (o,) + vjp(cot)
        return jax.jit(router), jax.jit(fwd), jax.jit(train)

    rows = all_rows(sets)
    smallest = {}
    for set_, fam, T, dt, lab in rows:
        smallest.setdefault((set_, fam, dt), T)
    for set_, fam, T, dt, lab in selected(rows, rows_filter, span, row_key):
        E, k, H, I = FAMILIES[fam]
        wr, gu, dn = np_weights(fam)
        x_np, cot_np = np_inputs(T, H)
        jdt = jnp.bfloat16 if dt == "bfloat16" else jnp.float32
        put = lambda a: jax.device_put(jnp.asarray(a).astype(jdt))  # noqa: E731
        x, cot, jwr = put(x_np), put(cot_np), put(wr)
        w1 = put(np.ascontiguousarray(gu.transpose(0, 2, 1)))       # [E, H, 2I]
        w2 = put(np.ascontiguousarray(dn.transpose(0, 2, 1)))       # [E, I, H]
        sides = [("jit", None)] if dt == "bfloat16" else [("jit", "highest"), ("jit_tf32", "tensorfloat32")]
        sides = [(sd + sfx, prec, mode) for sd, prec in sides
                 for sfx, mode in (("", "ragged"), ("_dense_gated", "dense"))]
        for side, prec, mode in sides:
            jax.config.update("jax_default_matmul_precision", prec)   # read at trace time
            r_f, f_f, t_f = make(fam, T, jdt, mode)
            flags = ((f"jax.lax.ragged_dot routed MoE (stable argsort by expert, bincount group sizes), jit; "
                      if mode == "ragged" else
                      "dense gated MoE (all experts, top k gate weights, jnp.einsum), jit; ")
                     + f"default_matmul_precision={prec}; XLA_PYTHON_CLIENT_MEM_FRACTION={memfrac}"
                     + (f"; {memfl}" if memfl else "") + f"; {proc}")
            chk = {}
            try:
                o = jax.block_until_ready(f_f(x, jwr, w1, w2))
                if T == smallest[(set_, fam, dt)]:
                    _, idx = r_f(x, jwr)
                    idx = np.asarray(idx)
                    xr = np.asarray(x).astype(np.float64)
                    cast = lambda a: np.asarray(put(a)).astype(np.float64)  # noqa: E731
                    ref, idx64 = ref_f64(xr, cast(wr), cast(gu), cast(dn), k, fam, idx=idx)
                    chk["fwd_rel_f64_same_routes"] = row_err(o, ref)
                    chk["tokens_routes_differ_f64"] = int((np.sort(idx, -1) != np.sort(idx64, -1)).any(-1).sum())
                del o
            except Exception as e:  # noqa: BLE001
                chk["error"] = repr(e)[:300]
            out.run(set_, lab + " forward", "default", side,
                    lambda f_f=f_f: (lambda: f_f(x, jwr, w1, w2)), C.jax_sync, flags=flags, check=chk)
            free_jax(jax)
            chk = {}
            try:
                g = jax.block_until_ready(t_f(x, jwr, w1, w2, cot))
                chk["finite"] = bool(all(bool(jnp.isfinite(t.astype(jnp.float32)).all()) for t in g))
                if T == smallest[(set_, fam, dt)] and mode == "ragged" and not (dt == "float32" and prec == "highest"):
                    jax.config.update("jax_default_matmul_precision", "highest")
                    _, _, t32 = make(fam, T, jnp.float32)
                    f32 = lambda a: a.astype(jnp.float32)  # noqa: E731
                    g32 = t32(f32(x), f32(jwr), f32(w1), f32(w2), f32(cot))
                    names = ["out", "dx", "d_router", "d_gate_up", "d_down"]
                    chk["train_rel_vs_jax_f32_highest"] = {
                        n: float(jnp.abs(f32(a) - b).max() / jnp.maximum(jnp.abs(b).max(), 1e-30))
                        for n, a, b in zip(names, g, g32)}
                    del g32
                    jax.config.update("jax_default_matmul_precision", prec)
                    r_f, f_f, t_f = make(fam, T, jdt, mode)
                    jax.block_until_ready(t_f(x, jwr, w1, w2, cot))
                del g
            except Exception as e:  # noqa: BLE001
                chk["error"] = repr(e)[:300]
                jax.config.update("jax_default_matmul_precision", prec)
            gc.collect()
            out.run(set_, lab + " train", "default", side,
                    lambda t_f=t_f: (lambda: t_f(x, jwr, w1, w2, cot)), C.jax_sync, flags=flags + "; jax.vjp", check=chk)
            del r_f, f_f, t_f
            free_jax(jax)
        jax.config.update("jax_default_matmul_precision", None)
        del x, cot, jwr, w1, w2
        free_jax(jax)


def free_jax(jax):
    """Between sides: drop the compiled programs and the buffers only they still hold, so one side's
    executables and outputs never take device memory from the next."""
    gc.collect()
    jax.clear_caches()


# ----------------------------------------------------------------------------- torch / Truestar


def torch_moe(fam, T):
    """A routed MoE on torch._grouped_mm (the grouped GEMM PyTorch ships for MoE)."""
    import torch
    import torch.nn.functional as F
    E, k, H, I = FAMILIES[fam]

    def moe(x, wr, gu, dn):
        w1, w2 = gu.transpose(-2, -1), dn.transpose(-2, -1)    # grouped_mm B [E, K, N] views
        logits = F.linear(x, wr)
        probs = torch.softmax(logits.float(), dim=-1)
        vals, idx = torch.topk(probs, k, dim=-1)
        vals = vals / vals.sum(-1, keepdim=True)
        if fam == "qwen3":
            vals = vals.to(x.dtype)
        e = idx.reshape(-1)
        order = torch.argsort(e, stable=True)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=x.device)
        counts = torch.zeros(E, dtype=torch.int64, device=x.device).index_add_(0, e, torch.ones_like(e))
        offs = torch.cumsum(counts, 0).to(torch.int32)
        xs = x[order // k]
        h = torch._grouped_mm(xs, w1, offs=offs)
        g, u = h.chunk(2, dim=-1)
        y = torch._grouped_mm(F.silu(g) * u, w2, offs=offs)
        y = y[inv].view(T, k, H)
        return (y.float() * vals.float()[..., None]).sum(1).to(x.dtype)
    return moe


def rows_agree(got, want, tol=5e-2):
    """moe_routed_bench's row rule: (row error over agreeing tokens, fraction of tokens off) vs a reference."""
    g, w = got.double().reshape(-1, got.shape[-1]), want.double().reshape(-1, want.shape[-1])
    row = (g - w).abs().amax(-1) / w.abs().max().clamp(min=1e-300)
    bad = row > tol
    return (float(row[~bad].max()) if bool((~bad).any()) else 0.0), float(bad.double().mean())


def hf_train(m, x3, cot3):
    """A training step of a module: forward and torch.autograd.grad of x and every parameter."""
    import torch
    xx = x3.detach().requires_grad_(True)
    ps = list(m.parameters())

    def f():
        o = m(xx)
        o = o[0] if isinstance(o, (tuple, list)) else o
        return torch.autograd.grad(o, [xx] + ps, cot3)
    return f


def tf32_build(torch, build):
    """A side that runs with PyTorch's TF32 policy on: on before its build (so the side's gate record
    shows it), back off once the side is timed (see run_side)."""
    def b():
        torch.backends.cuda.matmul.allow_tf32 = True
        return build()
    return b


SIDE_FLAGS = {
    "hf_eager": "transformers block, default experts implementation, eager",
    "hf_eager_tf32": "transformers block, eager, torch.backends.cuda.matmul.allow_tf32 = True",
    "grouped_mm_eager": "torch._grouped_mm routed MoE, eager",
    "hf_grouped_mm": "transformers block experts_implementation='grouped_mm', eager",
    "compile_max_autotune": "torch.compile(mode='max-autotune'), mode chosen as moe_routed_bench.compiled_side",
    "ts_compiled": "ir.import_module + compile_program (CUDA graphs default), verify off in timing",
    "ts_kernel": "transformers block with truestar.moe.routed_experts",
    "ts_kernel_segments_cublas": "truestar.moe.routed_experts, TRUESTAR_MOE_METHOD=segments (cuBLAS per expert)",
    "ts_kernel_tf32": "truestar.moe.routed_experts, torch.backends.cuda.matmul.allow_tf32 = True",
}
TF32_SIDES = ("hf_eager_tf32", "ts_kernel_tf32")


def segments(f):
    """Truestar's per expert cuBLAS form for one call (TRUESTAR_MOE_METHOD=segments)."""
    def g():
        os.environ["TRUESTAR_MOE_METHOD"] = "segments"
        try:
            return f()
        finally:
            os.environ.pop("TRUESTAR_MOE_METHOD", None)
    return g


def run_torch_like(out, fw, sets, rows_filter, span=None, row_key=None):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    import moe_routed_bench as MB      # sibling script: transformers block builder, compiled_side, Truestar sides
    dev = "cuda"
    for set_, fam, T, dt, lab in selected(all_rows(sets), rows_filter, span, row_key):
        MB._fresh_compile()
        E, k, H, I = FAMILIES[fam]
        tdt = getattr(torch, dt)
        wr_np, gu_np, dn_np = np_weights(fam)
        x_np, cot_np = np_inputs(T, H)
        x = torch.from_numpy(x_np).to(dev, tdt)
        cot = torch.from_numpy(cot_np).to(dev, tdt)
        blk = MB.build_block(fam, tdt)                 # transformers block, then the shared weights
        ex = MB.experts_of(blk)
        with torch.no_grad():
            blk.gate.weight.copy_(torch.from_numpy(wr_np))
            ex.gate_up_proj.copy_(torch.from_numpy(gu_np))
            ex.down_proj.copy_(torch.from_numpy(dn_np))
        x3, cot3 = x.view(1, T, H), cot.view(1, T, H)
        with torch.no_grad():
            want = MB.first(blk(x3)).detach().clone()   # the transformers eager block: every side's reference
        eager_g = [t.detach().clone() for t in hf_train(blk, x3, cot3)()]
        notes = {}
        ts_progs = None
        if fw == "truestar":
            try:
                ts_progs = MB.ts_programs(blk, x3)
            except Exception as e:  # noqa: BLE001 (a Truestar import failure is that side's error)
                ts_progs = e
        for phase in ("forward", "train"):
            sides = (torch_sides(torch, MB, phase, fam, T, dt, blk, ex, x, cot, x3, cot3, want, eager_g, notes)
                     if fw == "torch" else
                     truestar_sides(torch, MB, phase, dt, blk, x3, cot3, ts_progs))
            for side, build in sides.items():
                run_side(torch, MB, out, set_, f"{lab} {phase}", phase, side, build, want, eager_g, fw, notes)
            sides.clear()
            torch._dynamo.reset()        # the compiled graphs and their pools go before the next phase
            gc.collect()
            torch.cuda.empty_cache()
        del blk, ex, x, cot, x3, cot3, want, eager_g, ts_progs
        gc.collect()
        torch.cuda.empty_cache()


def torch_sides(torch, MB, phase, fam, T, dt, blk, ex, x, cot, x3, cot3, want, eager_g, notes):
    """{side: build} of the PyTorch sides of one phase; build() -> zero arg call, or raises."""
    sides = {}
    moe = torch_moe(fam, T)
    params = [blk.gate.weight, ex.gate_up_proj, ex.down_proj]
    fwd = phase == "forward"

    def own(fn):        # the routed grouped_mm MoE, one call of this phase
        if fwd:
            def f():
                with torch.no_grad():
                    return [fn(x, params[0], params[1], params[2])]
            return f
        xx = x.detach().requires_grad_(True)
        return lambda: list(torch.autograd.grad(fn(xx, *params), [xx] + params, cot))

    def module(m):      # a transformers block, one call of this phase
        if fwd:
            def f():
                with torch.no_grad():
                    return [MB.first(m(x3))]
            return f
        return hf_train(m, x3, cot3)

    sides["hf_eager"] = lambda: module(blk)
    if dt == "float32":
        sides["hf_eager_tf32"] = tf32_build(torch, lambda: module(blk))
    sides["grouped_mm_eager"] = lambda: own(moe)

    def hf_grouped():
        gm = MB.build_block(fam, getattr(torch, dt), impl="grouped_mm")
        own_p = dict(blk.named_parameters())
        for mod in gm.modules():              # the same weight tensors as every other side
            for nm in list(mod._parameters):
                full = next(n for n, q in gm.named_parameters() if q is mod._parameters[nm])
                mod._parameters[nm] = own_p[full]
        return module(gm)
    sides["hf_grouped_mm"] = hf_grouped

    def compiled():
        """torch.compile mode max-autotune of the routed grouped_mm MoE, the mode chosen as
        moe_routed_bench.compiled_side chooses; the transformers block if no mode of it works."""
        ref = [want] if fwd else eager_g
        res = {}

        def make_own(wrap):
            torch._dynamo.reset()
            return own(wrap(moe))
        call = MB.compiled_side(make_own, ref, res, f"{phase}_routed_grouped_mm")
        if call is None:
            def make_hf(wrap):
                torch._dynamo.reset()
                return module(wrap(MB.shared_copy(blk)))
            call = MB.compiled_side(make_hf, ref, res, f"{phase}_transformers_block")
        notes.update(res)
        if call is None:
            raise RuntimeError(f"torch.compile max-autotune: no mode runs and matches eager: {res}")
        return call
    sides["compile_max_autotune"] = compiled
    return sides


def truestar_sides(torch, MB, phase, dt, blk, x3, cot3, ts_progs):
    """{side: build} of the Truestar sides of one phase."""
    from truestar.compiler import compile_program
    sides = {}
    fwd = phase == "forward"

    def compiled():
        if isinstance(ts_progs, Exception):
            raise ts_progs
        prog, step, _names = ts_progs
        cp = compile_program(prog if fwd else step, "cuda", dt, allow_tf32=False, verify="off",
                             mixed=dt != "float32")
        args = [x3] if fwd else [x3, cot3]
        return lambda: cp(args)
    sides["ts_compiled"] = compiled
    kb = MB.patch_routed(MB.shared_copy(blk))

    def kernel():
        if fwd:
            def f():
                with torch.no_grad():
                    return kb(x3)
            return f
        return hf_train(kb, x3, cot3)
    sides["ts_kernel"] = kernel
    if dt == "float32":
        sides["ts_kernel_segments_cublas"] = lambda: segments(kernel())
        sides["ts_kernel_tf32"] = tf32_build(torch, kernel)
    return sides


def check_side(torch, MB, phase, r, want, eager_g):
    """The side's result against the transformers eager block (forward: the output; train: dx)."""
    r = list(r) if isinstance(r, (tuple, list)) else [r]
    if phase == "forward":
        err, off = rows_agree(MB.first(r).reshape(want.shape), want)
        return {"rel_to_hf_eager_agreeing_tokens": err, "tokens_off": off}
    dx = r[1] if len(r) == len(eager_g) + 1 else r[0]
    if dx.shape != eager_g[0].shape:
        dx = dx.reshape(eager_g[0].shape)
    err, off = rows_agree(dx, eager_g[0])
    return {"dx_rel_to_hf_eager_agreeing_tokens": err, "tokens_off": off,
            "finite": bool(all(bool(torch.isfinite(t).all()) for t in r))}


def run_side(torch, MB, out, set_, row, phase, side, build, want, eager_g, fw, notes):
    """Build, check, warm and time one side (bench_v2_common.timed through Out.run). A build or check
    that raises is the side's error row; TF32 sides are labelled tf32 and TF32 goes back off after
    them. ``notes``: the row's shared notes; the ones of this phase (the compile choice, filled while
    the compile side builds) go with the side."""
    chk, nt = {}, {}

    def built():
        call = build()
        nt.update({k_: v for k_, v in notes.items() if k_.startswith(phase)})
        try:
            chk.update(check_side(torch, MB, phase, call(), want, eager_g))
        except Exception as e:  # noqa: BLE001
            chk["error"] = repr(e)[:300]
        MB.warm(call)     # about 0.5 s of calls: Truestar's graphs and autotune settle before timing
        return call
    extra = {"tf32": True} if side in TF32_SIDES else {}
    flags = SIDE_FLAGS.get(side, side)
    if phase == "train" and fw == "torch":
        flags += "; autograd.grad of x and every parameter"
    try:
        out.run(set_, row, "default", side, built, C.torch_sync, flags=flags, check=chk, notes=nt, **extra)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.empty_cache()


def main():
    if C.orchestrating(sys.argv):     # the gate pass: every framework, one result file
        sys.exit(C.orchestrate(os.path.abspath(__file__), sys.argv[1:]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", required=True, choices=["torch", "jax", "truestar"])
    ap.add_argument("--sets", default="ts,pt,jx")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="")
    ap.add_argument("--span", default=None, choices=C.SPANS,
                    help="short = only the rows below T %d in this process, all = every row in this process; "
                         "unset (and no --row-key): the short rows process, then one process per long row" % LONG_T)
    ap.add_argument("--row-key", default=None, help="run only this row (its label) in this process")
    a = ap.parse_args()
    sets = set(a.sets.split(","))
    if a.span is None and a.row_key is None:
        sys.exit(C.run_row_processes(framework_commands(sys.executable, os.path.abspath(__file__), a.framework,
                                                        sets, a.out, a.rows)))
    out = C.Out(a.out, "S8", a.framework)
    if a.framework == "jax":
        run_jax(out, sets, a.rows, a.span, a.row_key)
    else:
        run_torch_like(out, a.framework, sets, a.rows, a.span, a.row_key)


if __name__ == "__main__":
    main()
