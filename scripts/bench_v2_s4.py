"""S4 decode, scoring v2 rows (three framework gate bench; scripts/bench_v2_common.py).

Sets:
* ts (class default): the 40 official rows of scripts/bench_decode_gap.py, labels
  ``<what> <dtype> B<B> N<N>``. attn: q [B, 16, 1, 128] against K, V [B, 4, N, 128] (GQA 4:1). block:
  the fair bench decode block (d 2048, 16 q heads, 4 KV heads, SwiGLU 5632, RMSNorm, rotary), KV cache
  written at N - 1, fully live. JAX keeps [B, T, H, D] (XLA's preferred layout), the cache is donated
  to a jitted step. PyTorch and Truestar time the same values (ts_attn_inputs, ts_block_inputs) with
  the cases and helpers of scripts/bench_decode_gap.py (imported, not copied): attn rows eager SDPA per
  forced backend and torch's own pick, the fastest forced backend replayed from a CUDA graph
  (``eager_graph``), torch.compile max-autotune (``compile_maxat``) and reduce-overhead
  (``compile_ro``) of DecodeAttn; block rows DecodeBlockInplace (in place cache) under both compile
  modes and captured whole in one CUDA graph (``eager_graph``). Truestar: compile_program default
  (``truestar``, attn only), graphed (``truestar_graph``), deterministic graphed (``truestar_det``)
  and the Lumen decode route graphed (``truestar_lumen_graph``); the block rows are graphed with the
  caches updated in place.
* pt (class default): ``pt gptfast step <dtype> B<B>``: one greedy decode step of an 8 layer model of
  the same blocks (vocab 32000) with a static KV cache of 2048 slots (position 1024 live, the rest
  masked), B 1, 8, 32. PyTorch side: in place cache buffers, torch.compile reduce-overhead (and
  max-autotune, eager CUDA graph); JAX: jit with the cache donated; Truestar: compile_program,
  graphed with the caches updated in place.
* pt (class default): ``pt flexpaged attn bfloat16 B8``: decode attention of 8 ragged sequences (640 to
  4096 keys) over a paged cache of 128 slot pages scattered over one pool (paged_case). PyTorch:
  FlexAttention with a PagedAttention block mask, compiled, also replayed from a CUDA graph; JAX: plain
  jax page gather by the table and dot_product_attention with key_value_seq_lengths (cuDNN, XLA) or a
  grouped einsum; Truestar: its fused paged attention op (serve/paged.py), compiled and graphed, and a
  page gather by the table plus its decode attention with a length mask (the JAX route), graphed.
* jx (class default): ``jx gen128 <dtype> B<B>``: 128 greedy tokens from position 512 with the same
  model, B 1, 8, 32. JAX: one jit with lax.while_loop (cache donated) and a Python loop of the jitted
  donated step; PyTorch: a Python loop of the compiled reduce-overhead step; Truestar: a loop of its
  graphed step.
Weights and inputs come from numpy with fixed seeds, the same values in every framework.

CLI: --framework torch|jax|truestar --sets ts,pt,jx --out FILE [--rows substr]
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_v2_common as C  # noqa: E402  (Out.row writes each side's "raw" round values and its preflight)

H, KV, HD, DIM, FFN = 16, 4, 128, 2048, 5632
VOCAB, LAYERS, NMAX, POS_STEP, POS_GEN, GEN = 32000, 8, 2048, 1024, 512, 128
EPS = 1e-6


def ts_rows():
    for what in ("attn", "block"):
        for dt in ("bfloat16", "float16"):
            for B in (1, 8):
                for N in (1024, 2048, 4096, 8192, 16384):
                    yield what, dt, B, N


def rope_np(pos):
    import numpy as np
    inv = 1.0 / 10000.0 ** (np.arange(0, HD, 2, dtype=np.float64) / HD)
    f = np.asarray(pos, np.float64).reshape(-1, 1) * inv[None]
    f = np.concatenate([f, f], -1)
    return np.cos(f), np.sin(f)


def round_to(x, dt):
    """numpy float64 rounded through dtype dt (bf16 via ml_dtypes when present, else float32 bits)."""
    import numpy as np
    if dt == "float16":
        return x.astype(np.float16).astype(np.float64)
    try:
        import ml_dtypes
        return x.astype(ml_dtypes.bfloat16).astype(np.float64)
    except ImportError:
        a = x.astype(np.float32).view(np.uint32)
        a = ((a + 0x7FFF + ((a >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
        return a.view(np.float32).astype(np.float64)


def block_weights(rng, scale=1.5):
    """weights stored [in, out] float32 (torch nn.Linear init scaled by 1.5, as the official block)."""
    import numpy as np

    def lin(i, o):
        b = 1.0 / np.sqrt(i)
        return (rng.uniform(-b, b, (i, o)) * scale).astype(np.float32)
    return {"n1": np.ones(DIM, np.float32), "n2": np.ones(DIM, np.float32),
            "wq": lin(DIM, H * HD), "wk": lin(DIM, KV * HD), "wv": lin(DIM, KV * HD), "wo": lin(H * HD, DIM),
            "w1": lin(DIM, FFN), "w3": lin(DIM, FFN), "w2": lin(FFN, DIM)}


def model_weights(seed=7):
    import numpy as np
    rng = np.random.default_rng(seed)
    w = {"emb": rng.standard_normal((VOCAB, DIM), dtype=np.float32),
         "layers": [block_weights(rng, 1.0) for _ in range(LAYERS)],
         "norm": np.ones(DIM, np.float32)}
    b = 1.0 / np.sqrt(DIM)
    w["head"] = rng.uniform(-b, b, (DIM, VOCAB)).astype(np.float32)
    return w


def caches_np(B, seed):
    import numpy as np
    rng = np.random.default_rng(seed)
    # [layer][k|v] [B, NMAX, KV, HD] (JAX layout; torch transposes to [B, KV, NMAX, HD])
    return [[rng.standard_normal((B, NMAX, KV, HD), dtype=np.float32) * 0.5 for _ in range(2)] for _ in range(LAYERS)]


def tokens_np(B, seed):
    import numpy as np
    return np.random.default_rng(seed).integers(0, VOCAB, (B, 1)).astype(np.int32)


def ts_attn_inputs(dt, B, N):
    """A ts attn row's inputs (the same values in every framework): q [B, 1, H, D], k, v [B, N, KV, D]
    float32, and the float64 reference of the inputs rounded to dt, [B, 1, H, D]."""
    import numpy as np
    rng = np.random.default_rng(1234 + B * 7 + N)
    qn = rng.standard_normal((B, 1, H, HD), dtype=np.float32)
    kn = rng.standard_normal((B, N, KV, HD), dtype=np.float32)
    vn = rng.standard_normal((B, N, KV, HD), dtype=np.float32)
    ref = ref_attn(*(round_to(t.astype(np.float64), dt) for t in (qn, kn, vn)))
    return qn, kn, vn, ref


def ts_block_inputs(dt, B, N):
    """A ts block row's inputs, float64 values rounded to dt: weights (stored [in, out]), x [B, 1, DIM],
    rotary cos and sin [1, D] at N - 1, caches [B, N, KV, D], and the float64 reference [B, 1, DIM]."""
    import numpy as np
    rng = np.random.default_rng(1234 + B * 7 + N)
    w = block_weights(rng)
    w = {k_: round_to(v_.astype(np.float64), dt) for k_, v_ in w.items()}
    xn = rng.standard_normal((B, 1, DIM))
    cos, sin = rope_np([N - 1])
    kn = rng.standard_normal((B, N, KV, HD))
    vn = rng.standard_normal((B, N, KV, HD))
    xn, cos, sin, kn, vn = (round_to(t, dt) for t in (xn, cos, sin, kn, vn))
    return w, xn, cos, sin, kn, vn, ref_block(w, xn, cos, sin, N - 1, kn, vn)


# ---------------------------------------------------------------------------- float64 references
def ref_attn(q, k, v):
    """q [B, 1, H, D], k, v [B, N, KV, D] float64 -> [B, 1, H, D]."""
    import numpy as np
    B, _, _, D = q.shape
    qg = q.reshape(B, KV, H // KV, D)                       # head h uses kv head h // 4
    s = np.einsum("bgrd,bngd->bgrn", qg, k) / np.sqrt(D)
    s -= s.max(-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(-1, keepdims=True)
    o = np.einsum("bgrn,bngd->bgrd", p, v)
    return o.reshape(B, 1, H, D)


def ref_block(w, x, cos, sin, pos, kc, vc):
    import numpy as np
    B = x.shape[0]

    def rms(t, g):
        return t / np.sqrt((t * t).mean(-1, keepdims=True) + EPS) * g

    def rot(t):
        h = t.shape[-1] // 2
        return t * cos + np.concatenate([-t[..., h:], t[..., :h]], -1) * sin
    a = rms(x, w["n1"])
    q = rot((a @ w["wq"]).reshape(B, 1, H, HD))
    k = rot((a @ w["wk"]).reshape(B, 1, KV, HD))
    v = (a @ w["wv"]).reshape(B, 1, KV, HD)
    kc = kc.copy()
    vc = vc.copy()
    kc[:, pos] = k[:, 0]
    vc[:, pos] = v[:, 0]
    o = ref_attn(q, kc, vc)
    x = x + o.reshape(B, 1, H * HD) @ w["wo"]
    b = rms(x, w["n2"])
    g = b @ w["w1"]
    return x + ((g / (1 + np.exp(-g))) * (b @ w["w3"])) @ w["w2"]


# ------------------------------------------------------------------------- paged decode attention row
# ``pt flexpaged attn bfloat16 B8``: one decode query per sequence ([B, 16 heads, 128], GQA 4:1) against
# that sequence's keys in a paged cache: pages of PAGE slots, each sequence's pages scattered over one
# pool in a seeded order, lengths PAGED_LENS (ragged). Every framework reads the same pages through the
# same page table, in its own pool layout: torch [1, KV, slots, D] (PagedAttention), JAX
# [pages, PAGE, KV, D], Truestar [slots, 1 layer, KV, D] (serve/paged.py).
PAGE = 128
PAGED_LENS = (1024, 1536, 2048, 3072, 4096, 640, 2560, 3584)
PAGED_POOL = 160          # pages in the pool (145 used)


def paged_case(dt):
    """(q [B, H, D], pool k, v [PAGED_POOL * PAGE, KV, D] float64 rounded to dt, table [B, M] int64,
    lens [B], float64 reference [B, H, D])."""
    import numpy as np
    B = len(PAGED_LENS)
    rng = np.random.default_rng(4242)
    M = max(-(-n // PAGE) for n in PAGED_LENS)
    order = rng.permutation(PAGED_POOL)
    table = np.zeros((B, M), np.int64)
    k = np.zeros((PAGED_POOL * PAGE, KV, HD))
    v = np.zeros((PAGED_POOL * PAGE, KV, HD))
    q = round_to(rng.standard_normal((B, H, HD)), dt)
    ref = np.zeros((B, H, HD))
    used = 0
    for b, n in enumerate(PAGED_LENS):
        kb = round_to(rng.standard_normal((n, KV, HD)), dt)
        vb = round_to(rng.standard_normal((n, KV, HD)), dt)
        for j in range(-(-n // PAGE)):
            pg = int(order[used])
            used += 1
            table[b, j] = pg
            m = min(PAGE, n - j * PAGE)
            k[pg * PAGE:pg * PAGE + m] = kb[j * PAGE:j * PAGE + m]
            v[pg * PAGE:pg * PAGE + m] = vb[j * PAGE:j * PAGE + m]
        ref[b] = ref_attn(q[b][None, None], kb[None], vb[None])[0, 0]
    return q, k, v, table, np.asarray(PAGED_LENS, np.int64), ref


def relmax(a, b):
    import numpy as np
    a = np.asarray(a, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


# ------------------------------------------------------------------------------------------- JAX
def jax_main(a, out):
    import numpy as np
    import jax
    import jax.numpy as jnp
    from jax import lax
    from bench_v2_common import jax_sync, timed
    jdt = {"bfloat16": jnp.bfloat16, "float16": jnp.float16}
    flags0 = {"XLA_FLAGS": os.environ.get("XLA_FLAGS", ""), "layout": "BTNH", "jit": True}

    def attend(impl, q, k, v, mask=None):
        """q [B, 1, H, D], k, v [B, N, KV, D]."""
        if impl == "einsum":      # grouped einsum, float32 scores and softmax
            B, _, _, D = q.shape
            qg = q.reshape(B, KV, H // KV, D)
            s = jnp.einsum("bgrd,bngd->bgrn", qg, k, preferred_element_type=jnp.float32) * (D ** -0.5)
            if mask is not None:
                s = jnp.where(mask.reshape(1, 1, 1, -1), s, -jnp.inf)
            p = jax.nn.softmax(s, axis=-1).astype(q.dtype)
            o = jnp.einsum("bgrn,bngd->bgrd", p, v, preferred_element_type=jnp.float32).astype(q.dtype)
            return o.reshape(B, 1, H, D)
        kw = {"implementation": impl}
        if mask is not None:
            kw["mask"] = mask.reshape(1, 1, 1, -1)
        return jax.nn.dot_product_attention(q, k, v, **kw)

    def block_fn(impl, w, x, cos, sin, pos, kc, vc):
        B = x.shape[0]

        def rms(t, g):
            return t * lax.rsqrt(jnp.mean(t * t, -1, keepdims=True) + jnp.asarray(EPS, t.dtype)) * g

        def rot(t):
            h = t.shape[-1] // 2
            return t * cos + jnp.concatenate([-t[..., h:], t[..., :h]], -1) * sin
        a_ = rms(x, w["n1"])
        q = rot((a_ @ w["wq"]).reshape(B, 1, H, HD))
        k = rot((a_ @ w["wk"]).reshape(B, 1, KV, HD))
        v = (a_ @ w["wv"]).reshape(B, 1, KV, HD)
        kc = lax.dynamic_update_slice(kc, k, (0, pos, 0, 0))
        vc = lax.dynamic_update_slice(vc, v, (0, pos, 0, 0))
        return x, q, kc, vc, a_

    def block_tail(w, x, o):
        B = x.shape[0]

        def rms(t, g):
            return t * lax.rsqrt(jnp.mean(t * t, -1, keepdims=True) + jnp.asarray(EPS, t.dtype)) * g
        x = x + o.reshape(B, 1, H * HD) @ w["wo"]
        b = rms(x, w["n2"])
        return x + (jax.nn.silu(b @ w["w1"]) * (b @ w["w3"])) @ w["w2"]

    def emit(set_, row, side, call, chk, fl, cls="default"):
        try:
            ms, rounds, inner = timed(call, jax_sync)
            out.row(set_, row, cls, side, ms=ms, rounds=rounds, inner=inner, check=chk, flags=fl)
        except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
            import traceback
            traceback.print_exc()
            out.row(set_, row, cls, side, error=f"{type(e).__name__}: {str(e)[:600]}", flags=fl)

    def fail(set_, row, side, e, fl):
        import traceback
        traceback.print_exc()
        out.row(set_, row, "default", side, error=f"{type(e).__name__}: {str(e)[:600]}", flags=fl)

    if "ts" in a.sets:
        for what, dt, B, N in ts_rows():
            lab = f"{what} {dt} B{B} N{N}"
            if a.rows and a.rows not in lab:
                continue
            if what == "attn":
                qn, kn, vn, ref = ts_attn_inputs(dt, B, N)
                xs = [jnp.asarray(t).astype(jdt[dt]) for t in (qn, kn, vn)]
                del qn, kn, vn
                for impl in ("cudnn", "xla", "einsum"):
                    fl = {**flags0, "implementation": impl}
                    try:
                        f = jax.jit(lambda q, k, v, impl=impl: attend(impl, q, k, v))
                        o1 = f(*xs)
                        o2 = f(*xs)
                        chk = {"rel_max_f64": relmax(np.asarray(o1.astype(jnp.float32)), ref),
                               "bitwise_repeat": bool(jnp.array_equal(o1, o2))}
                    except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
                        fail("ts", lab, f"jit_{impl}", e, fl)
                        continue
                    emit("ts", lab, f"jit_{impl}", lambda f=f: f(*xs), chk, fl)
                    jax.clear_caches()
                del xs
            else:
                w, xn, cos, sin, kn, vn, ref = ts_block_inputs(dt, B, N)
                wj = {k_: jnp.asarray(v_, jdt[dt]) for k_, v_ in w.items()}
                xj, cj, sj = (jnp.asarray(t, jdt[dt]) for t in (xn, cos, sin))
                posj = jnp.asarray(N - 1, jnp.int32)
                for impl in ("cudnn", "xla", "einsum"):
                    fl = {**flags0, "implementation": impl, "donate_argnums": [5, 6]}

                    def step(w_, x, c, s, p, kc, vc, impl=impl):
                        x, q, kc, vc, _ = block_fn(impl, w_, x, c, s, p, kc, vc)
                        return block_tail(w_, x, attend(impl, q, kc, vc)), kc, vc
                    try:
                        f = jax.jit(step, donate_argnums=(5, 6))
                        st = [jnp.asarray(kn, jdt[dt]), jnp.asarray(vn, jdt[dt])]
                        o1, st[0], st[1] = f(wj, xj, cj, sj, posj, st[0], st[1])
                        o2, st[0], st[1] = f(wj, xj, cj, sj, posj, st[0], st[1])
                        chk = {"rel_max_f64": relmax(np.asarray(o1.astype(jnp.float32)), ref),
                               "bitwise_repeat": bool(jnp.array_equal(o1, o2))}
                    except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
                        fail("ts", lab, f"jit_{impl}", e, fl)
                        continue

                    def call(f=f, st=st):
                        o, st[0], st[1] = f(wj, xj, cj, sj, posj, st[0], st[1])
                        return o
                    emit("ts", lab, f"jit_{impl}", call, chk, fl)
                    del st
                    jax.clear_caches()
                del wj

    lab = "pt flexpaged attn bfloat16 B8"
    if "pt" in a.sets and not (a.rows and a.rows not in lab):
        # plain jax: gather each sequence's pages from the page table, then attend over its own length
        dt = "bfloat16"
        qn, kn, vn, tab, lens, ref = paged_case(dt)
        B, M = tab.shape
        qj = jnp.asarray(qn, jdt[dt])[:, None]                                   # [B, 1, H, D]
        kj = jnp.asarray(kn.reshape(PAGED_POOL, PAGE, KV, HD), jdt[dt])
        vj = jnp.asarray(vn.reshape(PAGED_POOL, PAGE, KV, HD), jdt[dt])
        tj, lj = jnp.asarray(tab, jnp.int32), jnp.asarray(lens, jnp.int32)
        for impl in ("cudnn", "xla", "einsum"):
            fl = {**flags0, "implementation": impl, "paged": f"gather pages [pool, {PAGE}, KV, D] by table, key_value_seq_lengths"}

            def fpag(q, kp, vp, t, n, impl=impl):
                kk = kp[t].reshape(B, M * PAGE, KV, HD)
                vv = vp[t].reshape(B, M * PAGE, KV, HD)
                if impl == "einsum":
                    live = jnp.arange(M * PAGE)[None, :] < n[:, None]               # [B, S]
                    qg = q.reshape(B, KV, H // KV, HD)
                    s = jnp.einsum("bgrd,bngd->bgrn", qg, kk, preferred_element_type=jnp.float32) * (HD ** -0.5)
                    s = jnp.where(live[:, None, None, :], s, -jnp.inf)
                    p = jax.nn.softmax(s, axis=-1).astype(q.dtype)
                    o = jnp.einsum("bgrn,bngd->bgrd", p, vv, preferred_element_type=jnp.float32).astype(q.dtype)
                    return o.reshape(B, 1, H, HD)
                return jax.nn.dot_product_attention(q, kk, vv, key_value_seq_lengths=n, implementation=impl)
            try:
                f = jax.jit(fpag)
                o1 = f(qj, kj, vj, tj, lj)
                o2 = f(qj, kj, vj, tj, lj)
                chk = {"rel_max_f64": relmax(np.asarray(o1.astype(jnp.float32))[:, 0], ref),
                       "bitwise_repeat": bool(jnp.array_equal(o1, o2))}
            except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
                fail("pt", lab, f"jit_gather_{impl}", e, fl)
                continue
            emit("pt", lab, f"jit_gather_{impl}", lambda f=f: f(qj, kj, vj, tj, lj), chk, fl)
            jax.clear_caches()
        del kj, vj

    if "pt" in a.sets or "jx" in a.sets:
        W = model_weights()
        for dt in ("bfloat16",):
            wj = {"emb": jnp.asarray(W["emb"], jdt[dt]), "norm": jnp.asarray(W["norm"], jdt[dt]),
                  "head": jnp.asarray(W["head"], jdt[dt]),
                  "layers": [{k_: jnp.asarray(v_, jdt[dt]) for k_, v_ in L.items()} for L in W["layers"]]}
            c_np, s_np = rope_np(np.arange(NMAX))
            ctab, stab = jnp.asarray(c_np, jdt[dt]), jnp.asarray(s_np, jdt[dt])
            causal = jnp.arange(NMAX)[None, :] <= jnp.arange(NMAX)[:, None]

            def model_step(impl, w_, tok, pos, cache):
                """tok [B, 1] int32, pos int32 scalar, cache: list of (k, v) [B, NMAX, KV, HD]."""
                x = w_["emb"][tok[:, 0]][:, None, :]
                cos = lax.dynamic_slice_in_dim(ctab, pos, 1, 0)
                sin = lax.dynamic_slice_in_dim(stab, pos, 1, 0)
                mask = lax.dynamic_slice_in_dim(causal, pos, 1, 0)
                new = []
                for L, (kc, vc) in zip(w_["layers"], cache):
                    x, q, kc, vc, _ = block_fn(impl, L, x, cos, sin, pos, kc, vc)
                    x = block_tail(L, x, attend(impl, q, kc, vc, mask))
                    new.append((kc, vc))
                xf = x * lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + jnp.asarray(EPS, x.dtype)) * w_["norm"]
                logits = xf @ w_["head"]
                return jnp.argmax(logits, -1).astype(jnp.int32), new, logits

            for B in (1, 8, 32):
                cnp = caches_np(B, 99 + B)
                tok0 = tokens_np(B, 5 + B)

                def fresh():
                    return [(jnp.asarray(k_, jdt[dt]), jnp.asarray(v_, jdt[dt])) for k_, v_ in cnp]
                for impl in ("xla", "einsum", "cudnn"):
                    fl = {**flags0, "implementation": impl, "donate": "cache"}
                    lab = f"pt gptfast step {dt} B{B}"
                    if "pt" in a.sets and not (a.rows and a.rows not in lab):
                        try:
                            f = jax.jit(lambda w_, t, p, c, impl=impl: model_step(impl, w_, t, p, c)[:2],
                                        donate_argnums=(3,))
                            st = [fresh()]
                            tokj = jnp.asarray(tok0)
                            pj = jnp.asarray(POS_STEP, jnp.int32)
                            t1, st[0] = f(wj, tokj, pj, st[0])
                            chk = {"tokens_b0_8": np.asarray(t1)[:8, 0].tolist()}

                            def call(f=f, st=st, tokj=tokj, pj=pj):
                                t, st[0] = f(wj, tokj, pj, st[0])
                                return t
                            emit("pt", lab, f"jit_{impl}", call, chk, fl)
                        except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
                            fail("pt", lab, f"jit_{impl}", e, fl)
                        st = None
                        jax.clear_caches()
                    lab = f"jx gen128 {dt} B{B}"
                    if "jx" in a.sets and not (a.rows and a.rows not in lab):
                        # one jit: lax.while_loop over 128 tokens, cache donated
                        def gen(w_, tok, cache, impl=impl):
                            toks = jnp.zeros((tok.shape[0], GEN), jnp.int32)

                            def cond(c):
                                return c[0] < GEN

                            def body(c):
                                i, t, cc, ts_ = c
                                nt, cc, _ = model_step(impl, w_, t, jnp.asarray(POS_GEN, jnp.int32) + i, cc)
                                ts_ = lax.dynamic_update_slice(ts_, nt, (0, i))
                                return i + 1, nt, cc, ts_
                            _, _, cache, toks = lax.while_loop(cond, body, (jnp.asarray(0, jnp.int32), tok, cache, toks))
                            return toks, cache
                        try:
                            g = jax.jit(gen, donate_argnums=(2,))
                            st = [fresh()]
                            tokj = jnp.asarray(tok0)
                            r, st[0] = g(wj, tokj, st[0])
                            chk = {"tokens_b0_first8": np.asarray(r)[0, :8].tolist(),
                                   "tokens_sum": int(np.asarray(r).astype(np.int64).sum())}

                            def call(g=g, st=st, tokj=tokj):
                                r_, st[0] = g(wj, tokj, st[0])
                                return r_
                            emit("jx", lab, f"while_loop_{impl}", call, chk, {**fl, "loop": "lax.while_loop in one jit"})
                        except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
                            fail("jx", lab, f"while_loop_{impl}", e, fl)
                        st = None
                        # a Python loop of the jitted donated step
                        try:
                            f = jax.jit(lambda w_, t, p, c, impl=impl: model_step(impl, w_, t, p, c)[:2],
                                        donate_argnums=(3,))
                            st = [fresh()]
                            tokj = jnp.asarray(tok0)
                            poss = [jnp.asarray(POS_GEN + i, jnp.int32) for i in range(GEN)]

                            def loop(f=f, st=st, tokj=tokj, poss=poss):
                                t = tokj
                                for i in range(GEN):
                                    t, st[0] = f(wj, t, poss[i], st[0])
                                return t
                            t_last = loop()
                            chk = {"last_token_b0": int(np.asarray(t_last)[0, 0])}
                            emit("jx", lab, f"jit_step_loop_{impl}", loop, chk,
                                 {**fl, "loop": "python loop of a jitted donated step"})
                        except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
                            fail("jx", lab, f"jit_step_loop_{impl}", e, fl)
                        st = None
                        jax.clear_caches()


# ------------------------------------------------------------------------------- torch / truestar
def paged_row(lab, fw, emit, fail, graph_of):
    """The paged decode attention row (see paged_case): torch FlexAttention over a PagedAttention pool,
    compiled (default and max-autotune without cudagraphs), each also replayed from a CUDA graph;
    Truestar: torch.ops.truestar.paged_attention (serve/paged.py) imported and compiled, graphed."""
    import numpy as np
    import torch
    dt = torch.bfloat16
    qn, kn, vn, tab, lens, ref = paged_case("bfloat16")
    B, M = tab.shape

    def check(o):
        o = o.reshape(B, H, HD).double().cpu().numpy()
        return relmax(o, ref)
    if fw == "torch":
        from torch.nn.attention.experimental._paged_attention import PagedAttention
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        try:
            q = torch.from_numpy(qn).to("cuda", dt)[:, :, None].contiguous()                  # [B, H, 1, D]
            kc = torch.from_numpy(kn).to("cuda", dt).permute(1, 0, 2)[None].contiguous()     # [1, KV, slots, D]
            vc = torch.from_numpy(vn).to("cuda", dt).permute(1, 0, 2)[None].contiguous()
            pa = PagedAttention(PAGED_POOL, PAGE, B)
            for b, n in enumerate(lens.tolist()):           # the shared page table, not PagedAttention's own order
                pages = -(-n // PAGE)
                pa.page_table[b, :pages] = torch.from_numpy(tab[b, :pages]).cuda()
                pa.physical_to_logical[b, torch.from_numpy(tab[b, :pages]).cuda()] = torch.arange(pages, device="cuda")
                pa.capacity[b] = pages * PAGE
            pa.empty_pages = []
            lens_t = torch.from_numpy(lens).cuda()

            def live(b, h, q_idx, kv_idx):
                return kv_idx < lens_t[b]
            bm = create_block_mask(live, B, None, 1, M * PAGE, device="cuda", BLOCK_SIZE=PAGE)
            pbm = pa.convert_logical_block_mask(bm, kv_len=lens_t)
        except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
            for side in ("flex_compile", "flex_maxat"):
                fail("pt", lab, side, e, {"paged": "PagedAttention setup"})
            return
        for side, mode in (("flex_compile", None), ("flex_maxat", "max-autotune-no-cudagraphs")):
            fl = {"torch.compile": mode or "default", "attention": "flex_attention, PagedAttention block mask",
                  "page": PAGE, "enable_gqa": True}
            try:
                torch._dynamo.reset()
                fx = torch.compile(flex_attention, dynamic=False, **({"mode": mode} if mode else {}))

                def call(fx=fx):
                    return fx(q, kc, vc, block_mask=pbm, enable_gqa=True)
                o1 = call().clone()
                o2 = call()
                chk = {"rel_max_f64": check(o1), "bitwise_repeat": bool(torch.equal(o1, o2))}
                emit("pt", lab, side, call, chk, fl)
                emit("pt", lab, side + "_graph", graph_of(call), chk, {**fl, "cuda_graph": "torch.cuda.CUDAGraph"})
            except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
                fail("pt", lab, side, e, fl)
        # The other two baselines the decode kind requires (benchspec REQUIRED["decode"]): an eager
        # route replayed from a CUDA graph (gather the row's pages by the table, then SDPA with the
        # row's length as a mask, the same read as JAX's sides), and FlexAttention under
        # torch.compile mode reduce-overhead (torch's own CUDA graphs).
        import torch.nn.functional as F
        S = M * PAGE
        try:
            kp = torch.from_numpy(kn).to("cuda", dt)                                           # [slots, KV, D]
            vp = torch.from_numpy(vn).to("cuda", dt)
            slots = (torch.from_numpy(tab).cuda()[:, :, None] * PAGE
                     + torch.arange(PAGE, device="cuda")).reshape(-1)
            live = (torch.arange(S, device="cuda")[None, :] < lens_t[:, None])[:, None, None, :]

            def eager():
                k = kp.index_select(0, slots).view(B, S, KV, HD).transpose(1, 2)
                v = vp.index_select(0, slots).view(B, S, KV, HD).transpose(1, 2)
                return F.scaled_dot_product_attention(q, k, v, attn_mask=live, enable_gqa=True)
            fl = {"torch.compile": None, "attention": "index_select page gather + scaled_dot_product_attention "
                  "with a length mask", "page": PAGE, "cuda_graph": "torch.cuda.CUDAGraph"}
            o1 = eager().clone()
            chk = {"rel_max_f64": check(o1), "bitwise_repeat": bool(torch.equal(o1, eager()))}
            emit("pt", lab, "eager_graph", graph_of(eager), chk, fl)
        except Exception as e:  # noqa: BLE001
            fail("pt", lab, "eager_graph", e, {"attention": "page gather + SDPA, eager, graphed"})
        fl = {"torch.compile": "reduce-overhead", "attention": "flex_attention, PagedAttention block mask",
              "page": PAGE, "enable_gqa": True}
        try:
            torch._dynamo.reset()
            fro = torch.compile(flex_attention, dynamic=False, mode="reduce-overhead")

            def call_ro():
                return fro(q, kc, vc, block_mask=pbm, enable_gqa=True)
            o1 = call_ro().clone()
            chk = {"rel_max_f64": check(o1), "bitwise_repeat": bool(torch.equal(o1, call_ro()))}
            emit("pt", lab, "flex_ro", call_ro, chk, fl)
        except Exception as e:  # noqa: BLE001
            fail("pt", lab, "flex_ro", e, fl)
        return
    from truestar import ir
    from truestar.compiler import compile_program
    import truestar.serve.paged  # noqa: F401  (registers torch.ops.truestar.paged_attention)
    fl = {"route": "torch.ops.truestar.paged_attention, ir.import_module + compile_program(cuda, bfloat16) + graphed()",
          "page": PAGE}

    class PagedAttn(torch.nn.Module):
        def forward(self, q, kp, vp, table, pos):
            return torch.ops.truestar.paged_attention(q, kp, vp, table, pos, 0, PAGE, HD ** -0.5)
    try:
        ex = [torch.from_numpy(qn).float(), torch.from_numpy(kn).float()[:, None].contiguous(),
              torch.from_numpy(vn).float()[:, None].contiguous(), torch.from_numpy(tab),
              torch.from_numpy(lens - 1).view(B, 1)]
        prog = ir.import_module(PagedAttn(), tuple(ex), name="paged_attn_b8")
        cp = compile_program(prog, "cuda", "bfloat16")
        ins = [x.to("cuda", dt) if x.is_floating_point() else x.to("cuda") for x in ex]
        gp = cp.graphed()
        o1 = gp(ins)[0].clone()
        o2 = gp(ins)[0]
        chk = {"rel_max_f64": check(o1), "bitwise_repeat": bool(torch.equal(o1, o2))}
        emit("pt", lab, "truestar_graph", lambda: gp(ins), chk, fl)
    except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
        fail("pt", lab, "truestar_graph", e, fl)

    # the same read as JAX's sides: gather the row's pages by the table, then decode attention over the
    # gathered keys with the row's length as a mask (Truestar's split KV decode skips the dead blocks)
    import torch.nn.functional as F
    S = M * PAGE

    class GatherAttn(torch.nn.Module):
        def forward(self, q, kp, vp, table, lens):
            slots = (table[:, :, None] * PAGE + torch.arange(PAGE, device=table.device)).reshape(-1)
            k = kp.index_select(0, slots).view(B, S, KV, HD).transpose(1, 2)
            v = vp.index_select(0, slots).view(B, S, KV, HD).transpose(1, 2)
            live = torch.arange(S, device=table.device)[None, :] < lens[:, None]
            o = F.scaled_dot_product_attention(q[:, :, None, :], k, v, attn_mask=live[:, None, None, :],
                                               enable_gqa=True)
            return o[:, :, 0]
    fl = {"route": "index_select page gather + scaled_dot_product_attention with a length mask, "
                   "ir.import_module + compile_program(cuda, bfloat16) + graphed()", "page": PAGE}
    try:
        ex = [torch.from_numpy(qn).float(), torch.from_numpy(kn).float(), torch.from_numpy(vn).float(),
              torch.from_numpy(tab), torch.from_numpy(lens)]
        prog = ir.import_module(GatherAttn(), tuple(ex), name="paged_gather_b8")
        cp = compile_program(prog, "cuda", "bfloat16")
        ins = [x.to("cuda", dt) if x.is_floating_point() else x.to("cuda") for x in ex]
        gp2 = cp.graphed()
        o1 = gp2(ins)[0].clone()
        o2 = gp2(ins)[0]
        chk = {"rel_max_f64": check(o1), "bitwise_repeat": bool(torch.equal(o1, o2))}
        emit("pt", lab, "truestar_gather_graph", lambda: gp2(ins), chk, fl)
    except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
        fail("pt", lab, "truestar_gather_graph", e, fl)


# ------------------------------------------------------- ts rows: the PyTorch and Truestar sides
def ts_side(out, lab, name, build, fl, compiled=False, forced=False):
    """build() -> (call, check). Times ``call`` (C.timed: the gate preflight first) and writes the row;
    returns (record, call or None). Built and timed inside a CompileGuard: a compiled side that hit the
    recompile limit is an error, not a time. A forced SDPA backend torch has no kernel for is
    ``not_available`` (bench_decode_gap.forced_failure), never an error."""
    import traceback
    import bench_compile_state as CS
    import bench_decode_gap as DG
    try:
        with CS.CompileGuard() as guard:
            call, chk = build()
            ms, rounds, inner = C.timed(call, C.torch_sync)
        if compiled and guard.problems:
            raise RuntimeError("compiled baseline degraded: " + "; ".join(guard.problems))
        return out.row("ts", lab, "default", name, ms=ms, rounds=rounds, inner=inner, check=chk, flags=fl), call
    except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
        traceback.print_exc()
        if forced and "not_available" in DG.forced_failure(e):
            why = DG.forced_failure(e)["not_available"]
            return out.row("ts", lab, "default", name, not_available=why, notes=why, flags=fl), None
        return out.row("ts", lab, "default", name, error=f"{type(e).__name__}: {str(e)[:600]}", flags=fl), None


def _first(o):
    return o[0] if isinstance(o, (tuple, list)) else o


def ts_torch_attn(out, fw, lab, dt, B, N):
    """A ts attn row: q [B, 16, 1, 128], K, V [B, 4, N, 128] (bench_decode_gap.DecodeAttn)."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    import bench_decode_gap as DG
    tdt = getattr(torch, dt)
    qn, kn, vn, ref = ts_attn_inputs(dt, B, N)
    ex = [torch.from_numpy(t).transpose(1, 2).contiguous() for t in (qn, kn, vn)]   # [B, heads, T, D] float32
    xs = [t.to("cuda", tdt) for t in ex]
    ref_t = torch.from_numpy(np.ascontiguousarray(ref.transpose(0, 2, 1, 3))).cuda()

    def chk(o):
        return {"rel_max_f64": relmax(_first(o).transpose(1, 2).float().cpu().numpy(), ref)}

    if fw == "torch":
        eager = {}
        for be in ("flash", "efficient", "cudnn"):
            f = DG.sdpa_call(xs, be)
            rec, call = ts_side(out, lab, f"sdpa_{be}", lambda f=f: (f, chk(f())),
                                {"sdpa_backend": be, "forced": True}, forced=True)
            if call is not None and rec.get("ms"):
                eager[be] = (rec["ms"], call)
        dflt = lambda: F.scaled_dot_product_attention(*xs, enable_gqa=True)  # noqa: E731 (torch's own pick)
        ts_side(out, lab, "sdpa_default", lambda: (dflt, chk(dflt())), {"sdpa_backend": "torch default dispatch"})
        best = min(eager, key=lambda b: eager[b][0]) if eager else "default"
        base = eager[best][1] if eager else dflt

        def build_graph():
            g = DG.graph_of(base)
            return g, chk(g().clone())
        ts_side(out, lab, "eager_graph", build_graph,
                {"cuda_graph": "torch.cuda.CUDAGraph replay of eager SDPA", "sdpa_backend": best,
                 "picked": "the fastest forced backend timed in this row"})
        for key, mode in (("compile_maxat", "max-autotune"), ("compile_ro", "reduce-overhead")):
            def build_c(key=key, mode=mode):
                DG._fresh_compile()
                info, tools = {}, {}
                DG.compiled_side(DG.DecodeAttn, mode, xs, ref_t, info, tools, key)
                c = chk(tools[key]())
                c.update(cudagraph_skips=info[key]["cudagraph_skips"], compile_s=info[key]["compile_s"])
                return tools[key], c
            ts_side(out, lab, key, build_c, {"torch.compile": mode, "module": "bench_decode_gap.DecodeAttn"},
                    compiled=True)
        return
    from truestar import ir
    from truestar.compiler import compile_program
    prog = ir.import_module(DG.DecodeAttn(), tuple(ex), name=f"kvattn_b{B}_n{N}")
    for name, det, graphed in (("truestar", None, False), ("truestar_graph", None, True),
                               ("truestar_det", True, True), ("truestar_lumen_graph", None, True)):
        def build_t(name=name, det=det, graphed=graphed):
            with DG.lumen_env(name):
                cp = compile_program(prog, "cuda", dt, deterministic=det)
                o1 = cp(xs)[0].clone()          # Truestar's float64 check of the first call
                gp = cp.graphed() if graphed else None
                if gp is not None:
                    gp(xs)
            call = (lambda: gp(xs)) if graphed else (lambda: cp(xs))
            o2 = _first(call()).clone()
            o3 = _first(call())
            c = chk(o2)
            c["bitwise_repeat"] = DG.bitwise_same(o2, o3) and DG.bitwise_same(o1, o2)
            if "lumen" in name:
                c["lumen_launches"] = DG.lumen_launches()
            return call, c
        ts_side(out, lab, name, build_t, {"route": "compile_program(DecodeAttn)" + (" graphed" if graphed else ""),
                                          "deterministic": bool(det), "lumen": "lumen" in name})


def ts_torch_block(out, fw, lab, dt, B, N):
    """A ts block row: bench_decode_gap.DecodeBlockInplace (PyTorch, cache written in place) and
    DecodeBlock (Truestar, caches graphed with update), the weights of ts_block_inputs."""
    import numpy as np
    import torch
    import bench_decode_gap as DG
    tdt = getattr(torch, dt)
    w, xn, cos, sin, kn, vn, ref = ts_block_inputs(dt, B, N)
    sd = {"n1.weight": w["n1"], "n2.weight": w["n2"]}
    for k_ in ("wq", "wk", "wv", "wo", "w1", "w3", "w2"):
        sd[f"{k_}.weight"] = w[k_].T                     # nn.Linear layout [out, in]
    sd = {k_: torch.from_numpy(np.ascontiguousarray(v_)) for k_, v_ in sd.items()}
    ex = [torch.from_numpy(xn), torch.from_numpy(cos), torch.from_numpy(sin), torch.tensor([N - 1]),
          torch.from_numpy(np.ascontiguousarray(kn.transpose(0, 2, 1, 3))),
          torch.from_numpy(np.ascontiguousarray(vn.transpose(0, 2, 1, 3)))]       # caches [B, KV, N, D]
    ref_t = torch.from_numpy(ref).cuda()

    def dev_in():
        return [t.to("cuda", tdt) if t.is_floating_point() else t.to("cuda") for t in ex]

    def chk(o):
        return {"rel_max_f64": relmax(_first(o).float().cpu().numpy(), ref)}

    if fw == "torch":
        def inplace_block():
            mi = DG.DecodeBlockInplace()
            mi.load_state_dict(sd)
            return mi.to("cuda", tdt).eval()
        for key, mode in (("compile_maxat", "max-autotune"), ("compile_ro", "reduce-overhead")):
            def build_c(key=key, mode=mode):
                DG._fresh_compile()
                info, tools = {}, {}
                DG.compiled_side(inplace_block, mode, dev_in(), ref_t, info, tools, key)
                c = chk(tools[key]())
                c.update(cudagraph_skips=info[key]["cudagraph_skips"], compile_s=info[key]["compile_s"])
                return tools[key], c
            ts_side(out, lab, key, build_c, {"torch.compile": mode, "module": "bench_decode_gap.DecodeBlockInplace",
                                             "cache": "in place (index_copy_)"}, compiled=True)

        def build_g():
            info, tools = {}, {}
            DG.eager_graph_side(inplace_block, dev_in(), ref_t, info, tools)
            return tools["eager_graph"], chk(tools["eager_graph"]())
        ts_side(out, lab, "eager_graph", build_g, {"cuda_graph": "the eager block captured whole in one torch.cuda.CUDAGraph",
                                                   "module": "bench_decode_gap.DecodeBlockInplace"})
        return
    from truestar import ir
    from truestar.compiler import compile_program
    m32 = DG.DecodeBlock()
    m32.load_state_dict(sd)
    m32 = m32.float().eval()
    prog = ir.import_module(m32, tuple(t.float() if t.is_floating_point() else t for t in ex), name=f"decode_b{B}_n{N}")
    upd = {4: 1, 5: 2}
    for name, det in (("truestar_graph", None), ("truestar_det", True), ("truestar_lumen_graph", None)):
        def build_t(name=name, det=det):
            xs_t = dev_in()
            with DG.lumen_env(name):
                cp = compile_program(prog, "cuda", dt, deterministic=det)
                gp = cp.graphed(update=upd)
                o1 = gp(xs_t)[0].clone()
            o2 = gp(xs_t)[0]
            c = chk(o1)
            c["bitwise_repeat"] = DG.bitwise_same(o1, o2)
            if "lumen" in name:
                c["lumen_launches"] = DG.lumen_launches()
            return (lambda: gp(xs_t)), c
        ts_side(out, lab, name, build_t, {"route": "compile_program(DecodeBlock) graphed(update=caches)",
                                          "deterministic": bool(det), "lumen": "lumen" in name})


def ts_torch(a, out, fw):
    """The ts rows' PyTorch (fw torch) or Truestar (fw truestar) sides, one case at a time."""
    import torch
    import bench_decode_gap as DG
    for what, dt, B, N in ts_rows():
        lab = f"{what} {dt} B{B} N{N}"
        if a.rows and a.rows not in lab:
            continue
        DG._fresh_compile()
        (ts_torch_attn if what == "attn" else ts_torch_block)(out, fw, lab, dt, B, N)
        torch.cuda.empty_cache()


def torch_main(a, out):
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from bench_v2_common import timed, torch_sync
    tdt = {"bfloat16": torch.bfloat16, "float16": torch.float16}
    fw = a.framework
    torch.backends.cuda.matmul.allow_tf32 = False

    class Block(nn.Module):
        def __init__(self, w, dt):
            super().__init__()
            P = lambda x: nn.Parameter(torch.from_numpy(np.ascontiguousarray(x)).to(dt), requires_grad=False)  # noqa: E731
            self.n1, self.n2 = P(w["n1"]), P(w["n2"])
            for k in ("wq", "wk", "wv", "wo", "w1", "w3", "w2"):
                setattr(self, k, P(w[k].T))          # nn.Linear layout [out, in]

        @staticmethod
        def rms(x, g):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * g

        @staticmethod
        def rot(x, cos, sin):
            h = x.shape[-1] // 2
            return x * cos + torch.cat((-x[..., h:], x[..., :h]), dim=-1) * sin

        def forward(self, x, cos, sin, mask, pos, kc, vc, inplace):
            B = x.shape[0]
            a_ = self.rms(x, self.n1)
            q = self.rot(F.linear(a_, self.wq).view(B, 1, H, HD).transpose(1, 2), cos, sin)
            k = self.rot(F.linear(a_, self.wk).view(B, 1, KV, HD).transpose(1, 2), cos, sin)
            v = F.linear(a_, self.wv).view(B, 1, KV, HD).transpose(1, 2)
            if inplace:
                kc.index_copy_(2, pos, k)
                vc.index_copy_(2, pos, v)
            else:
                kc = kc.index_copy(2, pos, k)
                vc = vc.index_copy(2, pos, v)
            o = F.scaled_dot_product_attention(q, kc, vc, attn_mask=mask, enable_gqa=True)
            x = x + F.linear(o.transpose(1, 2).reshape(B, 1, H * HD), self.wo)
            b = self.rms(x, self.n2)
            return x + F.linear(F.silu(F.linear(b, self.w1)) * F.linear(b, self.w3), self.w2), kc, vc

    class Model(nn.Module):
        """Static cache decode model. inplace=True: caches are buffers written in place (the torch
        idiom); inplace=False: caches are inputs and outputs (Truestar's graphed update route)."""

        def __init__(self, W, dt, B, inplace, cnp):
            super().__init__()
            self.inplace = inplace
            self.emb = nn.Parameter(torch.from_numpy(W["emb"]).to(dt), requires_grad=False)
            self.norm = nn.Parameter(torch.from_numpy(W["norm"]).to(dt), requires_grad=False)
            self.head = nn.Parameter(torch.from_numpy(np.ascontiguousarray(W["head"].T)).to(dt), requires_grad=False)
            self.layers = nn.ModuleList([Block(L, dt) for L in W["layers"]])
            c, s = rope_np(np.arange(NMAX))
            self.register_buffer("ctab", torch.from_numpy(c).to(dt))
            self.register_buffer("stab", torch.from_numpy(s).to(dt))
            self.register_buffer("causal", torch.ones(NMAX, NMAX, dtype=torch.bool).tril())
            if inplace:
                for i, (k_, v_) in enumerate(cnp):
                    self.register_buffer(f"k{i}", torch.from_numpy(k_).to(dt).transpose(1, 2).contiguous())
                    self.register_buffer(f"v{i}", torch.from_numpy(v_).to(dt).transpose(1, 2).contiguous())

        def forward(self, tok, pos, *caches):
            x = F.embedding(tok, self.emb)                     # [B, 1, DIM]
            cos = self.ctab.index_select(0, pos)
            sin = self.stab.index_select(0, pos)
            mask = self.causal.index_select(0, pos).view(1, 1, 1, NMAX)
            new = []
            for i, L in enumerate(self.layers):
                if self.inplace:
                    kc, vc = getattr(self, f"k{i}"), getattr(self, f"v{i}")
                else:
                    kc, vc = caches[2 * i], caches[2 * i + 1]
                x, kc, vc = L(x, cos, sin, mask, pos, kc, vc, self.inplace)
                new += [kc, vc]
            xf = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * self.norm
            nt = torch.argmax(F.linear(xf, self.head), dim=-1)   # [B, 1]
            return nt if self.inplace else (nt, *new)

    def emit(set_, row, side, call, chk, fl):
        try:
            ms, rounds, inner = timed(call, torch_sync)
            out.row(set_, row, "default", side, ms=ms, rounds=rounds, inner=inner, check=chk, flags=fl)
        except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
            fail(set_, row, side, e, fl)

    def fail(set_, row, side, e, fl):
        import traceback
        traceback.print_exc()
        out.row(set_, row, "default", side, error=f"{type(e).__name__}: {str(e)[:600]}", flags=fl)

    def graph_of(fn):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            o = fn()
        torch.cuda.synchronize()

        def replay():
            g.replay()
            return o
        return replay

    if "ts" in a.sets:
        ts_torch(a, out, fw)
    lab = "pt flexpaged attn bfloat16 B8"
    if "pt" in a.sets and not (a.rows and a.rows not in lab):
        paged_row(lab, fw, emit, fail, graph_of)
    if not ("pt" in a.sets or "jx" in a.sets):
        return
    W = model_weights()
    dt = "bfloat16"
    for B in (1, 8, 32):
        cnp = caches_np(B, 99 + B)
        tok0 = torch.from_numpy(tokens_np(B, 5 + B)).long().cuda()
        lab_s, lab_g = f"pt gptfast step {dt} B{B}", f"jx gen128 {dt} B{B}"
        do_s = "pt" in a.sets and not (a.rows and a.rows not in lab_s)
        do_g = "jx" in a.sets and not (a.rows and a.rows not in lab_g)
        if fw == "torch":
            for mode in ("reduce-overhead", "max-autotune", "eager_graph"):
                torch._dynamo.reset()
                side = {"reduce-overhead": "compile_ro", "max-autotune": "compile_maxat"}.get(mode, mode)
                fl = {"torch.compile": mode, "cache": "in place buffers (index_copy_)", "sdpa": "attn_mask bool, enable_gqa"}
                try:
                    m = Model(W, tdt[dt], B, True, cnp).cuda().eval()
                    if mode == "eager_graph":
                        def stepf(m=m, t=None, p=None):
                            with torch.no_grad():
                                return m(t, p)
                    else:
                        cm = torch.compile(m, mode=mode, dynamic=False, fullgraph=True)

                        def stepf(cm=cm, t=None, p=None):
                            torch.compiler.cudagraph_mark_step_begin()
                            with torch.no_grad():
                                return cm(t, p)
                except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
                    for s_, l_, d_ in (("pt", lab_s, do_s), ("jx", lab_g, do_g)):
                        if d_:
                            fail(s_, l_, side, e, fl)
                    continue
                if do_s:
                    try:
                        pos = torch.tensor([POS_STEP], device="cuda")
                        if mode == "eager_graph":
                            call = graph_of(lambda: stepf(t=tok0, p=pos))
                        else:
                            call = lambda: stepf(t=tok0, p=pos)  # noqa: E731
                        t1 = call().clone()
                        emit("pt", lab_s, side, call, {"tokens_b0_8": t1[:8, 0].tolist()}, fl)
                    except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
                        fail("pt", lab_s, side, e, fl)
                if do_g:
                    try:
                        pos = torch.tensor([POS_GEN], device="cuda")
                        tok = tok0.clone()
                        if mode == "eager_graph":
                            gstep = graph_of(lambda: stepf(t=tok, p=pos))

                            def loop():
                                pos.fill_(POS_GEN)
                                tok.copy_(tok0)
                                for _ in range(GEN):
                                    tok.copy_(gstep())
                                    pos.add_(1)
                                return tok
                        else:
                            def loop():
                                p = torch.full((1,), POS_GEN, device="cuda", dtype=torch.long)
                                t = tok0
                                for _ in range(GEN):
                                    t = stepf(t=t, p=p).clone()
                                    p = p + 1
                                return t
                        r = loop()
                        emit("jx", lab_g, side, loop, {"last_token_b0": int(r[0, 0])}, {**fl, "loop": "python loop"})
                    except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
                        fail("jx", lab_g, side, e, fl)
                del m
                torch.cuda.empty_cache()
        else:
            from truestar import ir
            from truestar.compiler import compile_program
            fl = {"route": "ir.import_module + compile_program(cuda, bfloat16) + graphed(update=caches)"}
            try:
                m32 = Model(W, torch.float32, B, False, None).eval()
                ex_c = [torch.from_numpy(x).transpose(1, 2).contiguous() for kv in cnp for x in kv]
                prog = ir.import_module(m32, (tok0.cpu(), torch.tensor([POS_STEP])) + tuple(ex_c), name=f"gptfast_b{B}")
                cp = compile_program(prog, "cuda", dt)
                upd = {2 + i: 1 + i for i in range(2 * LAYERS)}
                del m32
            except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
                for s_, l_, d_ in (("pt", lab_s, do_s), ("jx", lab_g, do_g)):
                    if d_:
                        fail(s_, l_, "truestar_graph", e, fl)
                continue
            if do_s:
                try:
                    caches = [c.to("cuda", tdt[dt]) for c in ex_c]
                    pos = torch.tensor([POS_STEP], device="cuda")
                    gp = cp.graphed(update=upd)
                    xs = [tok0, pos] + caches
                    t1 = gp(xs)[0].clone()
                    emit("pt", lab_s, "truestar_graph", lambda: gp(xs), {"tokens_b0_8": t1[:8, 0].tolist()}, fl)
                    del gp, caches
                except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
                    fail("pt", lab_s, "truestar_graph", e, fl)
            if do_g:
                try:
                    caches = [c.to("cuda", tdt[dt]) for c in ex_c]
                    pos = torch.tensor([POS_GEN], device="cuda")
                    tok = tok0.clone()
                    gp = cp.graphed(update=upd)
                    xs = [tok, pos] + caches

                    def loop():
                        pos.fill_(POS_GEN)
                        tok.copy_(tok0)
                        for _ in range(GEN):
                            tok.copy_(gp(xs)[0])
                            pos.add_(1)
                        return tok
                    r = loop()
                    emit("jx", lab_g, "truestar_graph", loop, {"last_token_b0": int(r[0, 0])},
                         {**fl, "loop": "python loop, token and position written into the graphed inputs"})
                    del gp, caches
                except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
                    fail("jx", lab_g, "truestar_graph", e, fl)
            del cp
            torch.cuda.empty_cache()


def main():
    if C.orchestrating(sys.argv):     # the gate pass: every framework, one result file
        sys.exit(C.orchestrate(os.path.abspath(__file__), sys.argv[1:]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", required=True, choices=("torch", "jax", "truestar"))
    ap.add_argument("--sets", default="ts,pt,jx")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default=None)
    a = ap.parse_args()
    a.sets = a.sets.split(",")
    from bench_v2_common import Out
    out = Out(a.out, "S4", a.framework)
    if a.framework == "jax":
        jax_main(a, out)
    else:
        torch_main(a, out)


if __name__ == "__main__":
    main()
