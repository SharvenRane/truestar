"""S3 attention forward plus backward, scoring v2 rows (three framework gate bench; scripts/bench_v2_common.py).

Sets:
* ts (class deterministic): the 50 official rows of scripts/bench_attention_fwdbwd.py (bf16 and fp16 at
  D64 and D128, fp32 at D64; B x S = 16384 tokens, H x D = 1024, causal and full). Truestar sides
  ``truestar_step`` and ``truestar``; PyTorch sides ``sdpa_best`` (torch's own SDPA dispatch),
  ``sdpa_det`` (torch.use_deterministic_algorithms) and ``flex`` (FlexAttention under torch.compile
  max-autotune-no-cudagraphs), all built by bench_attention_fwdbwd.build_sides (not copied). JAX sides
  ``jit_cudnn`` and ``jit_xla`` under XLA_FLAGS --xla_gpu_deterministic_ops=true, plus the information
  side ``jit_cudnn_nondet`` (JAX default, no deterministic ops; "info": true).
* pt (class default): ``pt sdpa <shape>`` bf16 at the 10 official bf16 shapes, causal; ``pt flex
  <mask> <shape>`` sliding window and document masks at 2 shapes.
* jx (class default): ``jx dpa <shape>`` the same 10 shapes, causal, plus a Pallas GPU flash attention
  side for JAX where it can exist.
One measurement of a pt and jx shape is written under both row names (the same workload).

Every row carries the three PyTorch baselines its kind requires (benchspec REQUIRED["attention"]):
sdpa_best_available (``sdpa_best``, ``sdpa_best_mask``), deterministic_baseline (``sdpa_det``,
``sdpa_det_mask``) and flex_attention_autotuned (``flex``, ``flex_max_autotune_no_cudagraphs``). The
mask rows time SDPA with the dense bool mask: torch's own dispatch, and the same under
use_deterministic_algorithms(True) over the backends sdpa_det lists.

Sides that cannot exist are not attempted; the row records why (``not_available``, ``notes``):
* JAX cuDNN on float32 rows: cuDNN fused attention takes fp16, bf16 or fp8 only.
* JAX Pallas flash (jax.experimental.pallas.ops.gpu.attention_mgpu, the only Pallas GPU attention in
  jax 0.12.1): its kernels stage q, k, v and the backward operands in float16 shared memory (SMEM
  scratch typed jnp.float16), so bf16 inputs fail at the first copy ("src had type bfloat16 and dst
  had type float16"), and it issues wgmma, a Hopper (sm_90a) instruction. It is attempted only for a
  float16 row on a compute capability 9.0 GPU; no S3 row is float16 and pallas, so on the L40S and
  every bf16 row it is a recorded reason, not a run.
A real failure of a side (out of memory at its own allocation) stays an ``error``; a JAX side takes its
gate preflight before its first call, so an out of memory row carries the GPU's state right before it
(idle, no other process) and the device allocator's stats (``device_memory``: bytes_limit, peak).

The JAX child runs in two processes, one after the other, as the 0.5 run did: XLA_FLAGS deterministic
ops is process wide, so the ts deterministic sides run in one (``--det 1``), the information side and
the pt and jx rows in the other (``--det 0``). The framework child that starts them never imports JAX,
so each phase is alone on the GPU.

Memory and processes, the same for every framework: each framework child (each JAX phase) runs its short
rows in one process and every long row (S 8192 and 16384) in a process of its own, so a long row starts
on a fresh allocator with nothing of an earlier row alive. JAX preallocates 75% of the card by default;
its child takes XLA_PYTHON_CLIENT_MEM_FRACTION 0.95 (bench_v2_common.jax_memory_env, a caller's value
wins), as a JAX user whose row needs more than the default pool would. Donation is not used: the timed
step reads the same q, k, v, do every call, for every framework. The JAX sides' flags carry the settings
and the process.

Inputs come from one numpy seed per shape (the same values in every framework). Every side returns o,
dq, dk, dv for a cotangent do; the check is float64 o and dq of the last 256 query rows of head 0 of
batch 0, from the float32 inputs.

CLI: --framework torch|jax|truestar --sets ts,pt,jx --out FILE [--rows substr] [--det 1|0 (jax)]
     [--span all|short] [--row-key KEY]
Gate pass (all three frameworks, one result): bench_run.py --result R -- bench_v2_s3.py --sets ts,pt,jx --out R
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_v2_common as C  # noqa: E402  (Out.row writes each side's "raw" round values and its preflight)

TOKENS = 16384
S_LIST = (1024, 2048, 4096, 8192, 16384)
WINDOW = 1024
FLEX_SHAPES = (("bfloat16", 4, 4096, 16, 64), ("bfloat16", 2, 8192, 8, 128))

# the sides each framework times per set (bench_attention_fwdbwd.build_sides names)
TS_TORCH = ("sdpa_best", "sdpa_det", "flex")
PT_TORCH = ("sdpa_best", "sdpa_det", "flex", "sdpa_flash", "sdpa_cudnn", "sdpa_efficient")
TRUESTAR = ("truestar_step", "truestar")
MASK_SDPA = ("sdpa_best_mask", "sdpa_det_mask", "sdpa_efficient_mask", "sdpa_cudnn_mask")

CUDNN_FP32 = ("not attempted: cuDNN fused attention has no float32 kernel (it takes fp16, bf16 or fp8: "
              "\"Q must be fp16/bf16/fp8_e4m3fn/fp8_e5m2, got float32\" in the 0.5 run); this float32 row's "
              "JAX side is jit_xla")
PALLAS_DTYPE = ("not attempted: jax.experimental.pallas.ops.gpu.attention_mgpu (jax 0.12.1, the only Pallas GPU "
                "attention left) stages q, k, v and the backward operands in float16 shared memory (its SMEM "
                "scratch is typed jnp.float16), so {dt} inputs fail at the first copy (\"Expected dtypes to "
                "match but src had type bfloat16 and dst had type float16\" in the 0.5 run); casting the row "
                "to float16 would time another row")
PALLAS_ARCH = ("not attempted: attention_mgpu issues wgmma, a Hopper (sm_90a) instruction; this GPU has compute "
               "capability {cc}")


def shapes(dtypes, Ds, causals=(True, False)):
    for dt in dtypes:
        for D in Ds:
            for S in S_LIST:
                for c in causals:
                    yield dt, TOKENS // S, S, 1024 // D, D, c


def label(dt, B, S, H, D, c):
    return f"{dt} B{B} S{S} H{H} D{D} {'causal' if c else 'full'}"


def ts_shapes():
    yield from shapes(("bfloat16", "float16"), (64, 128))
    yield from shapes(("float32",), (64,))


def pt_shapes():
    yield from shapes(("bfloat16",), (64, 128), causals=(True,))


def flex_label(kind, dt, B, S, H, D):
    return f"pt flex {kind} {dt} B{B} S{S} H{H} D{D}"


def doc_lengths(S):
    """four documents of unequal length filling S (fixed)."""
    a = [S * 3 // 8, S // 8, S // 4]
    return a + [S - sum(a)]


def inputs_np(B, S, H, D, seed):
    import numpy as np
    r = np.random.default_rng(seed)
    return [r.standard_normal((B, S, H, D), dtype=np.float32) for _ in range(4)]


def seed_of(S, D):
    return S * 7 + D


def mask_np(kind, S):
    """[S, S] bool, True = attend."""
    import numpy as np
    i = np.arange(S)[:, None]
    j = np.arange(S)[None, :]
    if kind == "causal":
        return j <= i
    if kind == "full":
        return np.ones((S, S), bool)
    if kind == "swa":
        return (j <= i) & (i - j < WINDOW)
    if kind == "doc":
        d = np.repeat(np.arange(4), doc_lengths(S))
        return (j <= i) & (d[:, None] == d[None, :])
    raise ValueError(kind)


def ref_check(qn, kn, vn, don, mask_kind, rows=256):
    """float64 o and dq of batch 0, head 0, the LAST ``rows`` query rows (dq of a row needs only that
    row), from the float32 inputs."""
    import numpy as np
    q = qn[0, -rows:, 0].astype(np.float64)
    k = kn[0, :, 0].astype(np.float64)
    v = vn[0, :, 0].astype(np.float64)
    do = don[0, -rows:, 0].astype(np.float64)
    D = q.shape[-1]
    sc = D ** -0.5
    s = (q @ k.T) * sc
    m = mask_np(mask_kind, k.shape[0])[-rows:]
    s = np.where(m, s, -np.inf)
    s = s - s.max(-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(-1, keepdims=True)
    o = p @ v
    dp = do @ v.T
    ds = p * (dp - (dp * p).sum(-1, keepdims=True))
    dq = (ds @ k) * sc
    return o, dq


def rel(a, b):
    import numpy as np
    a = np.asarray(a, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def cudnn_reason(dt):
    """Why JAX cuDNN attention is not attempted for this row (None: attempted)."""
    return CUDNN_FP32 if dt == "float32" else None


def pallas_reason(dt, cc):
    """Why the Pallas (Mosaic GPU) flash side is not attempted (None: attempted). ``cc`` is the
    device compute capability as JAX reports it ("8.9" on the L40S)."""
    if dt != "float16":
        return PALLAS_DTYPE.format(dt=dt)
    if str(cc) != "9.0":
        return PALLAS_ARCH.format(cc=cc or "unknown")
    return None


def emit(out, labs, cls, side, **kw):
    """One side's record under every (set, row) of ``labs``: one measurement of the same workload. Each
    record keeps the side's gate preflight (Out.row hands it to the first record only)."""
    pf = C._PENDING["preflight"]
    recs = []
    for i, (s_, r_) in enumerate(labs):
        extra = dict(kw)
        if i and pf is not None:
            extra["preflight"] = pf
        recs.append(out.row(s_, r_, cls, side, **extra))
    return recs


# ------------------------------------------------------------------------ rows and their processes
LONG_S = 8192     # S 8192 and 16384: the rows whose working set nears the card; each runs in its own process


def ptjx_labels(lab, sets):
    return [(s_, p_ + lab) for s_, p_ in (("pt", "pt sdpa "), ("jx", "jx dpa ")) if s_ in sets]


def row_plan(sets, rows=None):
    """[(key, S)] of every row a child visits for ``sets``, in its order, after the ``--rows`` filter.
    The key names one row for ``--row-key``: "ts <label>", "ptjx <label>" or the flex row's label."""
    plan = []
    if "ts" in sets:
        for dt, B, S, H, D, c in ts_shapes():
            lab = label(dt, B, S, H, D, c)
            if not rows or rows in lab:
                plan.append(("ts " + lab, S))
    if "pt" in sets or "jx" in sets:
        for dt, B, S, H, D, c in pt_shapes():
            lab = label(dt, B, S, H, D, c)
            if not rows or any(rows in r_ for _, r_ in ptjx_labels(lab, sets)):
                plan.append(("ptjx " + lab, S))
    if "pt" in sets:
        for dt, B, S, H, D in FLEX_SHAPES:
            for kind in ("swa", "doc"):
                lab = flex_label(kind, dt, B, S, H, D)
                if not rows or rows in lab:
                    plan.append((lab, S))
    return plan


def wanted(a, key, S):
    """Whether this process takes the row (its --span / --row-key; the --rows filter is applied apart)."""
    return C.row_wanted(getattr(a, "span", None), getattr(a, "row_key", None), key, S >= LONG_S)


def process_note(a):
    return C.LONG_ROW_NOTE if getattr(a, "row_key", None) else (
        C.SHORT_ROWS_NOTE if getattr(a, "span", None) == "short" else "one process for every row")


def framework_commands(python, script, framework, sets, out, rows=None, det=None):
    """Every process of one framework child: for JAX its phases (jax_phase_commands, or the one ``det``
    asked), each split into a short rows process and one process per long row; for torch and Truestar the
    same split of one child. The same isolation for every framework."""
    if framework == "jax":
        bases = jax_phase_commands(python, script, sets, out, rows)
        if det is not None:
            bases = [b for b in bases if b[b.index("--det") + 1] == str(det)]
    else:
        bases = [[python, script, "--framework", framework, "--sets", ",".join(sets), "--out", out]
                 + (["--rows", rows] if rows else [])]
    cmds = []
    for b in bases:
        plan = row_plan(b[b.index("--sets") + 1].split(","), rows)
        cmds += C.row_process_commands(b, [k for k, S in plan if S >= LONG_S],
                                       short=any(S < LONG_S for _, S in plan))
    return cmds


def run_framework_processes(a, run=subprocess.call):
    """Runs one framework child's processes (framework_commands) with this interpreter, one after the
    other; a refused one refuses the run. This process imports neither torch nor JAX."""
    return C.run_row_processes(framework_commands(sys.executable, os.path.abspath(__file__), a.framework, a.sets,
                                                  a.out, a.rows, getattr(a, "det", None)), run=run)


def jax_phase_commands(python, script, sets, out, rows=None):
    """The JAX child's two processes: the ts deterministic sides (``--det 1``, when ts is asked), then
    the ts information side and the pt and jx rows (``--det 0``)."""
    phases = ([(1, "ts")] if "ts" in sets else []) + [(0, ",".join(sets))]
    cmds = []
    for det, s in phases:
        cmd = [python, script, "--framework", "jax", "--det", str(det), "--sets", s, "--out", out]
        if rows:
            cmd += ["--rows", rows]
        cmds.append(cmd)
    return cmds


def run_jax_phases(a, run=subprocess.call):
    """The JAX child's processes (framework_commands): each phase alone on the GPU, split by rows."""
    a.framework = "jax"
    return run_framework_processes(a, run=run)


# ------------------------------------------------------------------------------------------- JAX
def jax_main(a, out):
    import numpy as np
    import jax
    import jax.numpy as jnp
    jdt = {"bfloat16": jnp.bfloat16, "float16": jnp.float16, "float32": jnp.float32}
    det = a.det == 1
    flags = os.environ.get("XLA_FLAGS", "")
    memfl = {**C.jax_memory_flags(), "process": process_note(a)}
    C.jax_on_gpu(jax)      # a CPU fallback writes no JAX row
    try:
        cc = str(getattr(jax.devices()[0], "compute_capability", "") or "")
    except Exception:  # noqa: BLE001 (recorded as unknown)
        cc = ""

    def make(impl, causal, scale, window=None, mask=None):
        def attn(q, k, v):
            kw = dict(scale=scale, implementation=impl)
            if mask is not None:
                kw["mask"] = mask
            else:
                kw["is_causal"] = causal
            if window is not None:
                kw["local_window_size"] = window
            return jax.nn.dot_product_attention(q, k, v, **kw)

        def step(q, k, v, do):
            o, vjp = jax.vjp(attn, q, k, v)
            dq, dk, dv = vjp(do)
            return o, dq, dk, dv
        return jax.jit(step)

    def make_pallas(causal):
        def attn(q, k, v):
            from jax.experimental.pallas.ops.gpu import attention_mgpu as pa
            cfg = pa.TuningConfig(block_q=64, block_kv=64, max_concurrent_steps=2, causal=causal)
            return pa.attention(q, k, v, cfg)

        def step(q, k, v, do):
            o, vjp = jax.vjp(attn, q, k, v)
            return (o,) + tuple(vjp(do))
        return jax.jit(step)

    def device_memory():
        try:
            st = jax.devices()[0].memory_stats() or {}
            return {k: st.get(k) for k in ("bytes_limit", "bytes_in_use", "peak_bytes_in_use",
                                           "largest_free_block_bytes", "bytes_reserved")}
        except Exception as e:  # noqa: BLE001
            return {"unreadable": repr(e)}

    def skip(labs, cls, side, why, fl, info=False):
        emit(out, labs, cls, side, not_available=why, notes=why, flags=fl, **({"info": True} if info else {}))

    def run_side(labs, cls, side, fn, xs, refs, fl, info=False, cross=None, note=None):
        tag = {"info": True} if info else {}
        if note:
            tag["notes"] = note
        try:
            C.gate_case()      # a side that fails at its first call (out of memory) keeps the GPU's state before it
            r1 = fn(*xs)
            r2 = fn(*xs)
            jax.block_until_ready(r2)
            chk = {"bitwise_repeat": all(bool(jnp.array_equal(x, y)) for x, y in zip(r1, r2))}
            o = np.asarray(r1[0][0, -256:, 0].astype(jnp.float32))
            dq = np.asarray(r1[1][0, -256:, 0].astype(jnp.float32))
            chk.update(o_rel_f64=rel(o, refs[0]), dq_rel_f64=rel(dq, refs[1]))
            if cross is not None:
                dk = np.asarray(r1[2][0, -256:, 0].astype(jnp.float32))
                dv = np.asarray(r1[3][0, -256:, 0].astype(jnp.float32))
                if cross.get("dk") is None:
                    cross["dk"], cross["dv"] = dk, dv
                else:
                    chk["dk_rel_vs_first_side"] = rel(dk, cross["dk"])
                    chk["dv_rel_vs_first_side"] = rel(dv, cross["dv"])
            del r1, r2
            ms, rounds, inner = C.timed(lambda: fn(*xs), C.jax_sync)
            emit(out, labs, cls, side, ms=ms, rounds=rounds, inner=inner, check=chk, flags=fl, **tag)
        except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
            import traceback
            traceback.print_exc()
            msg = f"{type(e).__name__}: {str(e)[:600]}"
            if "RESOURCE_EXHAUSTED" in msg or "Out of memory" in msg:
                tag["device_memory"] = device_memory()
            emit(out, labs, cls, side, error=msg, flags=fl, **tag)

    def dev(arrs, dt):
        return [jnp.asarray(x).astype(jdt[dt]) for x in arrs]

    if "ts" in a.sets:
        for dt, B, S, H, D, c in ts_shapes():
            lab = label(dt, B, S, H, D, c)
            if (a.rows and a.rows not in lab) or not wanted(a, "ts " + lab, S):
                continue
            jax.config.update("jax_default_matmul_precision", "highest" if dt == "float32" else None)
            npx = inputs_np(B, S, H, D, seed_of(S, D))
            refs = ref_check(*npx, "causal" if c else "full")
            xs = dev(npx, dt)
            del npx
            cross = {}
            ef = {"XLA_FLAGS": flags, "layout": "BTNH", **memfl,
                  "jax_default_matmul_precision": "highest" if dt == "float32" else "default"}
            for impl in (("cudnn", "xla") if det else ("cudnn",)):
                side = f"jit_{impl}" + ("" if det else "_nondet")
                fl = {**ef, "implementation": impl}
                note = None if det else "JAX default (no deterministic ops): information only, not this row's class"
                why = cudnn_reason(dt) if impl == "cudnn" else None
                if why:
                    skip([("ts", lab)], "deterministic", side, why, fl, info=not det)
                    continue
                run_side([("ts", lab)], "deterministic", side, make(impl, c, D ** -0.5), xs, refs, fl,
                         info=not det, cross=cross, note=note)
                jax.clear_caches()
            del xs

    if not det and ("pt" in a.sets or "jx" in a.sets):
        for dt, B, S, H, D, c in pt_shapes():
            lab = label(dt, B, S, H, D, c)
            labs = ptjx_labels(lab, a.sets)
            if (a.rows and not any(a.rows in r_ for _, r_ in labs)) or not wanted(a, "ptjx " + lab, S):
                continue
            jax.config.update("jax_default_matmul_precision", None)
            npx = inputs_np(B, S, H, D, seed_of(S, D))
            refs = ref_check(*npx, "causal")
            xs = dev(npx, dt)
            del npx
            ef = {"XLA_FLAGS": flags, "layout": "BTNH", **memfl}
            cross = {}
            for impl in ("cudnn", "xla"):
                run_side(labs, "default", f"jit_{impl}", make(impl, c, D ** -0.5), xs, refs,
                         {**ef, "implementation": impl}, cross=cross)
                jax.clear_caches()
            if "jx" in a.sets:
                fl = {**ef, "implementation": "jax.experimental.pallas.ops.gpu.attention_mgpu.attention block 64x64"}
                why = pallas_reason(dt, cc)
                if why:
                    skip([("jx", "jx dpa " + lab)], "default", "pallas_flash", why, fl)
                else:
                    run_side([("jx", "jx dpa " + lab)], "default", "pallas_flash", make_pallas(c), xs, refs, fl,
                             cross=cross)
                    jax.clear_caches()
            del xs

    if not det and "pt" in a.sets:
        for dt, B, S, H, D in FLEX_SHAPES:
            for kind in ("swa", "doc"):
                lab = flex_label(kind, dt, B, S, H, D)
                if (a.rows and a.rows not in lab) or not wanted(a, lab, S):
                    continue
                jax.config.update("jax_default_matmul_precision", None)
                npx = inputs_np(B, S, H, D, seed_of(S, D) + 1)
                refs = ref_check(*npx, kind)
                xs = dev(npx, dt)
                del npx
                cross = {}
                mk = jnp.asarray(mask_np(kind, S))[None, None]
                if kind == "swa":
                    for impl in ("cudnn", "xla"):
                        run_side([("pt", lab)], "default", f"jit_{impl}_window",
                                 make(impl, True, D ** -0.5, window=(WINDOW - 1, 0)), xs, refs,
                                 {"XLA_FLAGS": flags, **memfl, "implementation": impl,
                                  "local_window_size": [WINDOW - 1, 0], "is_causal": True}, cross=cross)
                        jax.clear_caches()
                for impl in ("cudnn", "xla"):
                    run_side([("pt", lab)], "default", f"jit_{impl}_mask", make(impl, True, D ** -0.5, mask=mk),
                             xs, refs, {"XLA_FLAGS": flags, **memfl, "implementation": impl, "mask": "bool [1,1,S,S]"},
                             cross=cross)
                    jax.clear_caches()
                del xs, mk


# ------------------------------------------------------------------------------- torch / truestar
def check_of(r, refs):
    """o and dq of batch 0, head 0, the last 256 query rows (every side returns [B, H, S, D])."""
    o = r[0][0, 0, -256:].float().cpu().numpy()
    dq = r[1][0, 0, -256:].float().cpu().numpy()
    return {"o_rel_f64": rel(o, refs[0]), "dq_rel_f64": rel(dq, refs[1])}


def run_torch_side(out, labs, cls, name, build, refs, flags, failure):
    """build() -> (fn, info): fn() returns (o, dq, dk, dv) [B, H, S, D]. Checks two calls, times fn
    (C.timed: gate preflight first) inside a CompileGuard, writes one record per label. A failure is
    ``failure(name, exc)``: {"error": ...} or {"not_available": ...} (bench_attention_fwdbwd.side_failure)."""
    import traceback
    import torch
    import bench_compile_state as CS
    with CS.CompileGuard() as guard:
        try:
            fn, info = build()
            r1 = fn()
            r2 = fn()
            torch.cuda.synchronize()
            chk = check_of(r1, refs)
            chk["bitwise_repeat"] = all(torch.equal(x, y) for x, y in zip(r1, r2))
            del r1, r2
            ms, rounds, inner = C.timed(fn, C.torch_sync)
            got = {"ms": ms, "rounds": rounds, "inner": inner, "check": chk, **info}
        except Exception as e:  # noqa: BLE001 (the gate refusal GpuBusy is a SystemExit and passes through)
            traceback.print_exc()
            got = failure(name, e)
    if guard.problems and "not_available" not in got:      # a recompile or an eager flex fallback
        got = {"error": "compiled baseline degraded: " + "; ".join(guard.problems)}
    if "not_available" in got:
        got.setdefault("notes", got["not_available"])
    return emit(out, labs, cls, name, flags=flags, **got)


def named_sides(out, OB, labs, cls, names, q, k, v, do, scale, causal, tdt, refs, extra_flags=None):
    """The sides of bench_attention_fwdbwd.build_sides (q, k, v, do [B, S, H, D] contiguous)."""
    import torch
    for name in names:
        def build(name=name):
            side = OB.build_sides([name], q, k, v, do, scale, causal, tdt, None)[0]
            info = {}
            if side.note:
                info["notes"] = side.note
            if getattr(side, "backend", None):
                info["backend"] = side.backend
            if hasattr(side, "compile_s"):
                info["compile_s"] = side.compile_s
            return side.fwdbwd, info
        fl = {"official_side": name, "builder": "bench_attention_fwdbwd.build_sides", **(extra_flags or {})}
        if name == "flex":
            fl["torch.compile"] = OB.FLEX_MODE[0]
        if name == "sdpa_det":
            fl["torch.use_deterministic_algorithms"] = True
        run_torch_side(out, labs, cls, name, build, refs, fl, OB.side_failure)
        torch.cuda.empty_cache()


def mask_backend_choice(q, k, v, m, scale):
    """The SDPA backend torch's dispatch picks for a dense bool mask with nothing forced."""
    import torch
    from torch.nn.attention import SDPBackend
    try:
        return SDPBackend(torch._fused_sdp_choice(q, k, v, m, 0.0, False, scale=scale)).name
    except Exception as e:  # noqa: BLE001 (recorded as unknown, never guessed)
        return f"unknown ({type(e).__name__})"


def mask_sides(out, OB, lab, kind, q, k, v, do, scale, S, refs):
    """PyTorch on a flex row ([B, H, S, D]): FlexAttention with the block mask (autotuned and default
    compile), SDPA with the dense bool mask (torch's dispatch, deterministic, two forced backends)."""
    import contextlib
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    import bench_compile_state as CS
    if kind == "swa":
        def mm(b, h, qi, ki):
            return (qi >= ki) & (qi - ki < WINDOW)
    else:
        doc = torch.repeat_interleave(torch.arange(4, device="cuda"), torch.tensor(doc_lengths(S), device="cuda"))

        def mm(b, h, qi, ki):
            return (qi >= ki) & (doc[qi] == doc[ki])
    labs = [("pt", lab)]
    for mode in ("max-autotune-no-cudagraphs", "default"):
        def build(mode=mode):
            OB._fresh_compile()
            bm = create_block_mask(mm, None, None, S, S, device="cuda")
            fx = CS.strict_compile(flex_attention, mode)
            ql, kl, vl = (t.detach().clone().requires_grad_() for t in (q, k, v))

            def fn():
                o = fx(ql, kl, vl, block_mask=bm, scale=scale)
                return (o.detach(),) + torch.autograd.grad(o, (ql, kl, vl), do)
            return fn, {"notes": f"torch.compile(flex_attention, mode={mode!r}), block mask {kind}"}
        run_torch_side(out, labs, "default", f"flex_{mode.replace('-', '_')}", build, refs,
                       {"torch.compile": mode, "block_mask": kind, "window": WINDOW if kind == "swa" else None},
                       OB.side_failure)
        torch.cuda.empty_cache()
    m = torch.from_numpy(mask_np(kind, S)).to("cuda")
    every = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    for name in MASK_SDPA:
        be = {"sdpa_best_mask": None, "sdpa_det_mask": every, "sdpa_efficient_mask": [SDPBackend.EFFICIENT_ATTENTION],
              "sdpa_cudnn_mask": [SDPBackend.CUDNN_ATTENTION]}[name]
        on = name == "sdpa_det_mask"

        def build(be=be, on=on, name=name):
            ql, kl, vl = (t.detach().clone().requires_grad_() for t in (q, k, v))
            det = OB._Deterministic(on)         # torch.use_deterministic_algorithms(True) around the call
            pick = (lambda: contextlib.nullcontext()) if be is None else (lambda: sdpa_kernel(be))

            def fn():
                with det:
                    with pick():
                        o = F.scaled_dot_product_attention(ql, kl, vl, attn_mask=m, scale=scale)
                    return (o.detach(),) + torch.autograd.grad(o, (ql, kl, vl), do)
            info = {}
            if name == "sdpa_best_mask":
                info["backend"] = mask_backend_choice(q, k, v, m, scale)
                info["notes"] = f"torch SDPA default dispatch choice for the bool mask (not timed): {info['backend']}"
            return fn, info
        fl = {"sdpa_backend": name, "attn_mask": "bool [S,S]"}
        if on:
            fl["torch.use_deterministic_algorithms"] = True
        failure = (lambda n, e: OB.side_failure("sdpa_efficient" if "efficient" in n else "sdpa_cudnn", e)) \
            if name in ("sdpa_efficient_mask", "sdpa_cudnn_mask") else OB.side_failure
        run_torch_side(out, labs, "default", name, build, refs, fl, failure)
        torch.cuda.empty_cache()


def truestar_mask_side(out, OB, lab, kind, q, k, v, do, scale, S, dt, refs):
    """Truestar on a flex row: the truestar_step route (ir.grad of an SDPA module, one compiled
    program) with the mask as a bool attn_mask input."""
    import torch
    import torch.nn.functional as F

    def build():
        from truestar import ir
        from truestar.compiler import compile_program
        m = torch.from_numpy(mask_np(kind, S)).to("cuda")

        class Attn(torch.nn.Module):
            def forward(self, q_, k_, v_, m_):
                return F.scaled_dot_product_attention(q_, k_, v_, attn_mask=m_, scale=scale)
        prog = ir.import_module(Attn(), tuple(torch.zeros(q.shape) for _ in range(3)) + (m.cpu(),))
        gp = ir.grad(prog, [x.name for x in prog.inputs[:3]], seed="input")
        cp = compile_program(gp, "cuda", dt)
        xs = [q, k, v, m, do]
        cp(xs)
        cp._clone = False
        return (lambda: tuple(cp(xs))), {}
    run_torch_side(out, [("pt", lab)], "default", "truestar_step_mask", build, refs,
                   {"route": "ir.grad(SDPA attn_mask) compile_program", "mask": kind},
                   lambda n, e: {"error": f"{type(e).__name__}: {str(e)[:600]}"})


def torch_main(a, out):
    import torch
    import bench_attention_fwdbwd as OB   # the official script: its own sides (not copied)
    tdt = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    fw = a.framework
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def dev(npx, dt):
        return [torch.from_numpy(x).to("cuda").to(tdt[dt]).contiguous() for x in npx]

    if "ts" in a.sets:
        names = TS_TORCH if fw == "torch" else TRUESTAR
        note = {"class": "deterministic row; sdpa_best and flex are the kind's required baselines (torch default "
                         "mode), sdpa_det is torch.use_deterministic_algorithms(True)"} if fw == "torch" else {}
        for dt, B, S, H, D, c in ts_shapes():
            lab = label(dt, B, S, H, D, c)
            if (a.rows and a.rows not in lab) or not wanted(a, "ts " + lab, S):
                continue
            OB._fresh_compile()
            npx = inputs_np(B, S, H, D, seed_of(S, D))
            refs = ref_check(*npx, "causal" if c else "full")
            q, k, v, do = dev(npx, dt)
            del npx
            named_sides(out, OB, [("ts", lab)], "deterministic", names, q, k, v, do, D ** -0.5, c, tdt[dt], refs, note)
            del q, k, v, do
            torch.cuda.empty_cache()
    if "pt" in a.sets or "jx" in a.sets:
        names = PT_TORCH if fw == "torch" else TRUESTAR
        for dt, B, S, H, D, c in pt_shapes():
            lab = label(dt, B, S, H, D, c)
            labs = ptjx_labels(lab, a.sets)
            if (a.rows and not any(a.rows in r_ for _, r_ in labs)) or not wanted(a, "ptjx " + lab, S):
                continue
            OB._fresh_compile()
            npx = inputs_np(B, S, H, D, seed_of(S, D))
            refs = ref_check(*npx, "causal")
            q, k, v, do = dev(npx, dt)
            del npx
            named_sides(out, OB, labs, "default", names, q, k, v, do, D ** -0.5, c, tdt[dt], refs)
            del q, k, v, do
            torch.cuda.empty_cache()
    if "pt" in a.sets:
        for dt, B, S, H, D in FLEX_SHAPES:
            for kind in ("swa", "doc"):
                lab = flex_label(kind, dt, B, S, H, D)
                if (a.rows and a.rows not in lab) or not wanted(a, lab, S):
                    continue
                OB._fresh_compile()
                npx = inputs_np(B, S, H, D, seed_of(S, D) + 1)
                refs = ref_check(*npx, kind)
                q, k, v, do = (t.transpose(1, 2).contiguous() for t in dev(npx, dt))   # [B, H, S, D]
                del npx
                if fw == "torch":
                    mask_sides(out, OB, lab, kind, q, k, v, do, D ** -0.5, S, refs)
                else:
                    truestar_mask_side(out, OB, lab, kind, q, k, v, do, D ** -0.5, S, dt, refs)
                del q, k, v, do
                torch.cuda.empty_cache()


def main():
    if C.orchestrating(sys.argv):     # the gate pass: every framework, one result file
        sys.exit(C.orchestrate(os.path.abspath(__file__), sys.argv[1:]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", required=True, choices=("torch", "jax", "truestar"))
    ap.add_argument("--sets", default="ts,pt,jx")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default=None)
    ap.add_argument("--det", type=int, default=None, choices=(0, 1),
                    help="jax: 1 = XLA_FLAGS deterministic ops (the ts sides), 0 = JAX default (info side, pt, "
                         "jx); unset: both, each in its own process")
    ap.add_argument("--span", default=None, choices=C.SPANS,
                    help="short = only the rows below S %d in this process, all = every row in this process; "
                         "unset (and no --row-key): the short rows process, then one process per long row" % LONG_S)
    ap.add_argument("--row-key", default=None, help="run only this row (a row_plan key) in this process")
    a = ap.parse_args()
    a.sets = a.sets.split(",")
    if a.span is None and a.row_key is None:
        sys.exit(run_framework_processes(a))
    if a.framework == "jax" and a.det is None:
        ap.error("a JAX row process needs --det")
    if a.framework == "jax":
        C.jax_memory_env()          # the pool, before jax is imported
    if a.framework == "jax" and a.det == 1:
        f = os.environ.get("XLA_FLAGS", "")
        if "xla_gpu_deterministic_ops" not in f:
            os.environ["XLA_FLAGS"] = (f + " --xla_gpu_deterministic_ops=true").strip()
    out = C.Out(a.out, "S3", a.framework)
    if a.framework == "jax":
        jax_main(a, out)
    else:
        torch_main(a, out)


if __name__ == "__main__":
    main()
