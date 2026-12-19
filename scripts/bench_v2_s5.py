"""S5 GEMM rows for scoring v2 (three framework gate bench; scripts/bench_v2_common.py).

    python scripts/bench_v2_s5.py --framework torch|jax|truestar --sets ts,pt,jx --out FILE.jsonl [--rows substr]

Sets:
* ts: the 42 official rows of scripts/bench_lumen_gemm.py, all three frameworks in this script: Truestar
  (Lumen, the official schedule lists and tuners of bench_lumen_gemm.py), PyTorch (cublas and
  compile_max_autotune, REQUIRED["gemm"]) and JAX, on the same numpy inputs (run_ts_torch_like). Row label
  as score031 prints it, e.g. ``C/S5_gemm_half_900.json square 4096x4096x4096 float16 kn``. Clocks: lock
  900 MHz for the fp32 and half rows and 1200 MHz for the tf32 rows (official locks); select with --rows.
  tf32 rows run every torch side with TF32 on and carry ``"tf32": true``.
* pt (PyTorch favoured, 1500 MHz): bf16 and fp16 squares 4096 and 8192 (out in the operand dtype); fp8 E4M3
  rowwise scaled GEMM (A [M,K] per row scale, B [N,K] per row scale, bfloat16 out) at 4096 and 8192.
* jx (JAX favoured, 1500 MHz): bf16 squares 4096 and 8192 with a float32 output (float32 accumulation
  kept); fp8 E4M3 dot with a float32 output (no scales) at 4096 and 8192.

Inputs: numpy default_rng(seed) standard normals, the same in every process; fp8 codes are made by each
framework from the same float32 values (rowwise scale = amax / 448, round to nearest even, saturate).
Each side checks a row block of its output against a float64 product of the exact operands it read.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_v2_common as C  # noqa: E402  (Out.row writes each side's "raw" round values and its preflight)

FP8_MAX = 448.0
CHECK_ROWS = 64

# ----------------------------------------------------------------------------- row lists


def ts_rows():
    """(label, prec, kind, M, N, K, dtype, b_layout) in the official order of bench_lumen_gemm.py."""
    out = []
    f32 = [("square", s, s, s, "kn") for s in (512, 1024, 2048, 4096)]
    f32 += [("mlp", 4096, 4096, 1024, "nk"), ("mlp", 4096, 1024, 4096, "nk"), ("mlp", 256, 4096, 4096, "nk"),
            ("mlp", 32, 4096, 4096, "nk"), ("llm", 4096, 11008, 4096, "nk"), ("llm", 4096, 4096, 11008, "nk"),
            ("decode", 1, 11008, 4096, "nk"), ("decode", 16, 11008, 4096, "nk")]
    for prec, fn in (("fp32", "B/S5_gemm_fp32_900.json"), ("tf32", "C/S5_gemm_tf32_1200.json")):
        for kind, M, N, K, bl in f32:
            out.append((f"{fn} {kind} {M}x{N}x{K} float32 {bl}", prec, kind, M, N, K, "float32", bl))
    half = [("square", s, s, s, "float16", "kn") for s in (512, 1024, 2048, 4096, 8192)]
    half += [("square", 4096, 4096, 4096, "bfloat16", "kn")]
    for M, N, K in ((4096, 11008, 4096), (4096, 4096, 11008)):
        half += [("llm", M, N, K, "float16", "nk"), ("llm", M, N, K, "bfloat16", "nk")]
    for M in (1, 16, 32, 64):
        half += [("decode", M, 11008, 4096, "float16", "nk"), ("decode", M, 4096, 11008, "float16", "nk")]
    fn = "C/S5_gemm_half_900.json"
    for kind, M, N, K, dt, bl in half:
        out.append((f"{fn} {kind} {M}x{N}x{K} {dt} {bl}", "half", kind, M, N, K, dt, bl))
    return out


def pt_rows():
    out = []
    for dt in ("bfloat16", "float16"):
        for s in (4096, 8192):
            out.append((f"pt {dt} square {s}x{s}x{s}", "half", s, dt))
    for s in (4096, 8192):
        out.append((f"pt fp8_e4m3 rowwise {s}x{s}x{s} bfloat16out", "fp8row", s, "float8_e4m3fn"))
    return out


def jx_rows():
    out = []
    for s in (4096, 8192):
        out.append((f"jx bfloat16 square {s}x{s}x{s} float32out", "half_f32out", s, "bfloat16"))
    for s in (4096, 8192):
        out.append((f"jx fp8_e4m3 {s}x{s}x{s} float32out", "fp8plain", s, "float8_e4m3fn"))
    return out


# ----------------------------------------------------------------------------- inputs (numpy, shared)


def np_inputs(M, N, K, bl, bias=False, seed=None):
    rng = np.random.default_rng(M * 7 + N * 3 + K if seed is None else seed)
    a = rng.standard_normal((M, K), dtype=np.float32)
    b = rng.standard_normal((K, N) if bl == "kn" else (N, K), dtype=np.float32)
    v = rng.standard_normal((N,), dtype=np.float32) if bias else None
    return a, b, v


def rel_block(out_rows, a64_rows, b64_kn, bias64=None, relu=False):
    """Relative Frobenius error of an output row block against float64."""
    ref = a64_rows @ b64_kn
    if bias64 is not None:
        ref = ref + bias64
    if relu:
        ref = np.maximum(ref, 0)
    o = np.asarray(out_rows, dtype=np.float64)
    n = np.linalg.norm(ref)
    return float(np.linalg.norm(o - ref) / n) if n else 0.0


# ----------------------------------------------------------------------------- JAX


def run_jax(out, sets, rows_filter):
    import jax
    import jax.numpy as jnp
    from jax import lax
    import ml_dtypes  # noqa: F401  (ships with jax; numpy float8 / bfloat16)

    def dev(x, dt):
        return jax.device_put(jnp.asarray(x).astype(dt))

    def check_of(o, a_used, b_used_kn, bias=None, relu=False):
        r = min(CHECK_ROWS, o.shape[0])
        a64 = np.asarray(a_used[:r]).astype(np.float64)
        b64 = np.asarray(b_used_kn).astype(np.float64)
        return rel_block(np.asarray(o[:r]).astype(np.float64), a64, b64,
                         None if bias is None else np.asarray(bias).astype(np.float64), relu)

    if "ts" in sets:
        for lab, prec, kind, M, N, K, dt, bl in ts_rows():
            if rows_filter and rows_filter not in lab:
                continue
            fused = kind == "mlp"
            a_np, b_np, v_np = np_inputs(M, N, K, bl, bias=fused)
            jdt = {"float32": jnp.float32, "float16": jnp.float16, "bfloat16": jnp.bfloat16}[dt]
            a, b = dev(a_np, jdt), dev(b_np, jdt)
            v = dev(v_np, jdt) if fused else None
            if prec == "fp32":
                p, ctx, flags = lax.Precision.HIGHEST, "highest", "precision=HIGHEST, default_matmul_precision=highest (no TF32)"
            elif prec == "tf32":
                p, ctx, flags = lax.Precision.DEFAULT, "tensorfloat32", "precision=DEFAULT under default_matmul_precision=tensorfloat32"
            else:
                p, ctx, flags = None, None, f"preferred_element_type={dt} (operand dtype out, f32 accumulate in cuBLAS)"

            def mm(a, b, v=None, bl=bl, p=p, jdt=jdt, fused=fused):
                bb = b if bl == "kn" else b.T
                y = jnp.dot(a, bb, precision=p, preferred_element_type=jdt)
                if fused:
                    y = jax.nn.relu(y + v)
                return y
            f = jax.jit(mm)
            args = (a, b, v) if fused else (a, b)

            jax.config.update("jax_default_matmul_precision", ctx)   # process wide, read at trace time

            def build(f=f, args=args):
                jax.block_until_ready(f(*args))
                return lambda: f(*args)
            try:
                o = jax.block_until_ready(f(*args))
                bkn = b if bl == "kn" else b.T
                chk = {"rel_fro_f64_first_rows": check_of(o, a, bkn, v, fused), "rows_checked": min(CHECK_ROWS, M)}
            except Exception as e:  # noqa: BLE001
                chk = {"error": repr(e)[:300]}
            if os.environ.get("S5_LOOP_ONLY") != "1":
                out.run("ts", lab, "default", "jit", build, C.jax_sync, flags=flags, check=chk,
                        notes="jnp.dot under jax.jit; b_layout nk = b stored [N,K] used as b.T; mlp = relu(a @ w.T + bias)")
            if os.environ.get("S5_LOOP") != "1":
                continue
            # one jit runs LOOP GEMMs in a lax.fori_loop (no per call dispatch): each iteration reads
            # a + 0 * c[0, 0] of the previous result, so XLA can neither hoist nor merge the GEMMs; the cost
            # of that elementwise add over a is included. Time per GEMM = call time / LOOP.
            LOOP = 50

            def looped(a, b, v=None, mm=mm, M=M, N=N, jdt=jdt):
                def body(i, c):
                    s = (c[0, 0] * 0).astype(a.dtype)
                    return mm(a + s, b, v)
                return lax.fori_loop(0, LOOP, body, jnp.zeros((M, N), jdt))
            fl = jax.jit(looped)

            def build_l(fl=fl, args=args):
                jax.block_until_ready(fl(*args))
                return lambda: fl(*args)
            try:
                ol = jax.block_until_ready(fl(*args))
                chk_l = {"rel_fro_f64_first_rows": check_of(ol, a, b if bl == "kn" else b.T, v, fused),
                         "rows_checked": min(CHECK_ROWS, M)}
            except Exception as e:  # noqa: BLE001
                chk_l = {"error": repr(e)[:300]}
            base_row = out.row

            def per_gemm(set_, row, cls, side, ms=None, rounds=None, inner=None, **kw):
                if ms is not None:
                    ms, rounds = ms / LOOP, [r / LOOP for r in rounds]
                return base_row(set_, row, cls, side, ms=ms, rounds=rounds, inner=inner, **kw)
            out.row = per_gemm
            try:
                out.run("ts", lab, "default", "jit_fori_loop50", build_l, C.jax_sync,
                        flags=flags + f"; {LOOP} GEMMs in one jit via lax.fori_loop, a + 0*c[0,0] dependency, ms per GEMM",
                        check=chk_l)
            finally:
                out.row = base_row

    def sq(s, seed):
        rng = np.random.default_rng(seed)
        return rng.standard_normal((s, s), dtype=np.float32), rng.standard_normal((s, s), dtype=np.float32)

    def q8_rows(x):     # numpy float32 [R, K] -> (codes float8 [R,K], scale float32 [R])
        s = (np.abs(x).max(axis=1) / FP8_MAX).astype(np.float32)
        return x, s

    for set_, rows in (("pt", pt_rows()), ("jx", jx_rows())):
        if set_ not in sets:
            continue
        for lab, kind, s, dt in rows:
            if rows_filter and rows_filter not in lab:
                continue
            a_np, b_np = sq(s, s + (1 if set_ == "jx" else 0))
            if kind in ("half", "half_f32out"):
                jdt = jnp.bfloat16 if dt == "bfloat16" else jnp.float16
                odt = jnp.float32 if kind == "half_f32out" else jdt
                a, b = dev(a_np, jdt), dev(b_np, jdt)          # b [K, N]
                f = jax.jit(lambda a, b, odt=odt: jnp.dot(a, b, preferred_element_type=odt))
                args = (a, b)
                flags = f"jnp.dot preferred_element_type={jnp.dtype(odt).name}"
                ck = lambda o, a=a, b=b: check_of(o, a, b)  # noqa: E731
            else:
                # fp8: A [M,K], B [N,K]; rowwise scales for "fp8row", unit scales for "fp8plain"
                if kind == "fp8row":
                    sa = (np.abs(a_np).max(1) / FP8_MAX).astype(np.float32)
                    sb = (np.abs(b_np).max(1) / FP8_MAX).astype(np.float32)
                else:
                    sa = np.ones(s, np.float32)
                    sb = np.ones(s, np.float32)
                a8 = jax.device_put(jnp.clip(jnp.asarray(a_np / sa[:, None]), -FP8_MAX, FP8_MAX).astype(jnp.float8_e4m3fn))
                b8 = jax.device_put(jnp.clip(jnp.asarray(b_np / sb[:, None]), -FP8_MAX, FP8_MAX).astype(jnp.float8_e4m3fn))
                jsa, jsb = jax.device_put(jnp.asarray(sa)), jax.device_put(jnp.asarray(sb))
                if kind == "fp8row":
                    f = jax.jit(lambda a8, b8, sa, sb: (jnp.dot(a8, b8.T, preferred_element_type=jnp.float32)
                                                       * sa[:, None] * sb[None, :]).astype(jnp.bfloat16))
                    args = (a8, b8, jsa, jsb)
                    flags = "jnp.dot(f8e4m3, f8e4m3.T, preferred_element_type=float32) * row scales -> bfloat16 (XLA fp8 gemm rewrite)"
                else:
                    f = jax.jit(lambda a8, b8: jnp.dot(a8, b8.T, preferred_element_type=jnp.float32))
                    args = (a8, b8)
                    flags = "jnp.dot(f8e4m3, f8e4m3.T, preferred_element_type=float32)"
                deq_a = np.asarray(a8).astype(np.float64) * sa[:, None]
                deq_b = np.asarray(b8).astype(np.float64) * sb[:, None]
                ck = lambda o, deq_a=deq_a, deq_b=deq_b: rel_block(  # noqa: E731
                    np.asarray(o[:CHECK_ROWS]).astype(np.float64), deq_a[:CHECK_ROWS], deq_b.T)
            try:
                o = jax.block_until_ready(f(*args))
                hlo = f.lower(*args).compile().as_text()
                calls = sorted({ln.split('custom_call_target="')[1].split('"')[0]
                                for ln in hlo.splitlines() if 'custom_call_target="' in ln})
                chk = {"rel_fro_f64_first_rows": ck(o), "rows_checked": CHECK_ROWS, "xla_custom_calls": calls}
            except Exception as e:  # noqa: BLE001
                chk = {"error": repr(e)[:300]}
            out.run(set_, lab, "default", "jit", lambda f=f, args=args: (lambda: f(*args)), C.jax_sync,
                    flags=flags, check=chk)


# ----------------------------------------------------------------------------- torch and Truestar


def run_torch_like(out, fw, sets, rows_filter):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    dev = "cuda"
    if "ts" in sets:
        run_ts_torch_like(out, fw, rows_filter)

    def sq(s, seed):
        rng = np.random.default_rng(seed)
        return rng.standard_normal((s, s), dtype=np.float32), rng.standard_normal((s, s), dtype=np.float32)

    def q8(x_np, s_np):
        x = torch.from_numpy(x_np / s_np[:, None]).to(dev).clamp(-FP8_MAX, FP8_MAX)
        return x.to(torch.float8_e4m3fn)

    if fw == "truestar":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # bench_lumen_gemm.py is a sibling
        from truestar.lumen import gemm as LG
        from truestar.quant import kernels as QK
        from truestar.quant.formats import QuantAct, QuantWeight, parse
        import bench_lumen_gemm as BLG   # the official script's Lumen schedule list and tuner

    for set_, rows in (("pt", pt_rows()), ("jx", jx_rows())):
        if set_ not in sets:
            continue
        for lab, kind, s, dt in rows:
            if rows_filter and rows_filter not in lab:
                continue
            a_np, b_np = sq(s, s + (1 if set_ == "jx" else 0))
            if kind in ("half", "half_f32out"):
                tdt = getattr(torch, dt)
                odt = torch.float32 if kind == "half_f32out" else tdt
                a = torch.from_numpy(a_np).to(dev).to(tdt)
                b = torch.from_numpy(b_np).to(dev).to(tdt)        # [K, N]
                a64, b64 = a[:CHECK_ROWS].double().cpu().numpy(), b.double().cpu().numpy()
                ck = lambda o, a64=a64, b64=b64: rel_block(o[:CHECK_ROWS].double().cpu().numpy(), a64, b64)  # noqa: E731
                sides = {}
                if fw == "torch":
                    if odt == tdt:
                        sides["cublas"] = (lambda a=a, b=b: torch.matmul(a, b), "torch.matmul (cuBLAS)")
                        fn = lambda x, y: torch.matmul(x, y)  # noqa: E731
                    else:
                        sides["cublas"] = (lambda a=a, b=b: torch.mm(a, b, out_dtype=torch.float32),
                                           "torch.mm(out_dtype=float32) (cuBLAS, f32 accumulator kept)")
                        fn = lambda x, y: torch.mm(x, y, out_dtype=torch.float32)  # noqa: E731
                    sides["compile_max_autotune"] = ("compile", fn)
                else:
                    o_buf = torch.empty(s, s, device=dev, dtype=odt)
                    if odt == tdt:
                        cfg, tried, _bits = BLG.lumen_tune(a, b, "kn", o_buf)
                    else:
                        cfg = tune_lumen_f32out(LG, BLG, a, b, o_buf)
                    od = "float32" if odt == torch.float32 else None
                    sides["lumen"] = (lambda a=a, b=b, cfg=cfg, o_buf=o_buf, od=od:
                                      LG.matmul(a, b, b_layout="kn", out_dtype=od, config=cfg, out=o_buf),
                                      f"truestar.lumen.gemm.matmul config {cfg} out_dtype {od or dt}")
            else:
                if kind == "fp8row":
                    sa_np = (np.abs(a_np).max(1) / FP8_MAX).astype(np.float32)
                    sb_np = (np.abs(b_np).max(1) / FP8_MAX).astype(np.float32)
                    odt = torch.bfloat16
                else:
                    sa_np = np.ones(s, np.float32)
                    sb_np = np.ones(s, np.float32)
                    odt = torch.float32
                a8, b8 = q8(a_np, sa_np), q8(b_np, sb_np)              # [M,K], [N,K]
                sa = torch.from_numpy(sa_np).to(dev)
                sb = torch.from_numpy(sb_np).to(dev)
                deq_a = a8[:CHECK_ROWS].double().cpu().numpy() * sa_np[:CHECK_ROWS, None]
                deq_b = b8.double().cpu().numpy() * sb_np[:, None]
                ck = lambda o, deq_a=deq_a, deq_b=deq_b: rel_block(  # noqa: E731
                    o[:CHECK_ROWS].double().cpu().numpy(), deq_a, deq_b.T)
                sides = {}
                if fw == "torch":
                    if kind == "fp8row":
                        sca, scb = sa[:, None].contiguous(), sb[None, :].contiguous()
                        desc = "torch._scaled_mm rowwise (scale_a [M,1], scale_b [1,N]) out bfloat16"
                    else:
                        sca = scb = torch.ones((), device=dev)
                        desc = "torch._scaled_mm tensorwise unit scales out float32"
                    fn = lambda x, y, p, q, odt=odt: torch._scaled_mm(x, y.t(), scale_a=p, scale_b=q, out_dtype=odt)  # noqa: E731
                    sides["scaled_mm"] = (lambda a8=a8, b8=b8, sca=sca, scb=scb, fn=fn: fn(a8, b8, sca, scb), desc)
                    sides["compile_max_autotune"] = ("compile", fn, (a8, b8, sca, scb))
                    if kind == "fp8row":
                        # the same math through cuBLASLt's tensorwise fp8 GEMM (unit scales, float32 out) and
                        # the row scales applied after it (the form XLA emits); kept if faster on sm_89
                        one = torch.ones((), device=dev)
                        fe = lambda x, y, p, q, one=one: (torch._scaled_mm(x, y.t(), scale_a=one, scale_b=one,  # noqa: E731
                                                                          out_dtype=torch.float32)
                                                          * p[:, None] * q[None, :]).to(torch.bfloat16)
                        sides["scaled_mm_tensor_rowscale_epilogue"] = (
                            lambda a8=a8, b8=b8, fe=fe: fe(a8, b8, sa, sb),
                            "torch._scaled_mm tensorwise unit scales out float32, then * row scales -> bfloat16 (eager)")
                        sides["compile_max_autotune_rowscale_epilogue"] = ("compile", fe, (a8, b8, sa, sb))
                else:
                    act = QuantAct(parse("fp8_e4m3:channel"), a8, sa.contiguous())
                    if kind == "fp8row":
                        w = QuantWeight(parse("fp8_e4m3:channel"), (s, s), b8, sb.contiguous())
                    else:
                        w = QuantWeight(parse("fp8_e4m3:tensor"), (s, s), b8, torch.ones(1, device=dev))
                    sides["quant_fp8"] = (lambda act=act, w=w, odt=odt: QK.matmul_fp8(act, w, out_dtype=odt),
                                          f"truestar.quant.kernels.matmul_fp8 ({w.fmt.spec}, rowwise act) out {odt}")
            time_sides(torch, out, set_, lab, sides, ck, (a, b))
            torch.cuda.empty_cache()


def time_sides(torch, out, set_, lab, sides, ck, default_args, **extra):
    """Check and time the sides of one row. ``sides``: {side: (call, description)} or
    {side: ("compile", fn[, args])} for torch.compile max-autotune of fn on args (default_args)."""
    for side, spec in sides.items():
        if spec[0] == "compile":
            fn = spec[1]
            cargs = spec[2] if len(spec) > 2 else default_args

            def build(fn=fn, cargs=cargs):
                cf = torch.compile(fn, mode="max-autotune", dynamic=False)
                cf(*cargs)
                torch.cuda.synchronize()
                return lambda: cf(*cargs)
            try:
                call = build()
                chk = {"rel_fro_f64_first_rows": ck(call()), "rows_checked": CHECK_ROWS}
            except Exception as e:  # noqa: BLE001
                chk = {"error": repr(e)[:300]}
                call = None
            out.run(set_, lab, "default", side, (lambda call=call, build=build: call or build()),
                    C.torch_sync, flags="torch.compile(mode='max-autotune', dynamic=False)", check=chk, **extra)
            continue
        call, desc = spec
        try:
            chk = {"rel_fro_f64_first_rows": ck(call()), "rows_checked": CHECK_ROWS}
        except Exception as e:  # noqa: BLE001
            chk = {"error": repr(e)[:300]}
        out.run(set_, lab, "default", side, lambda call=call: call, C.torch_sync, flags=desc, check=chk, **extra)


def run_ts_torch_like(out, fw, rows_filter):
    """The Truestar and PyTorch sides of the ts rows, as scripts/bench_lumen_gemm.py times them, on the
    numpy inputs the JAX side reads. PyTorch: cublas (torch.matmul, or addmm + relu for the mlp rows)
    and compile_max_autotune of the same call. Truestar: Lumen with the official schedule list and tuner
    (bench_lumen_gemm.lumen_tune for half rows; lumen_tune32 for float32: strict FMA order for fp32,
    TF32 mma for tf32, the mlp epilogue fused). tf32 rows run every torch side with TF32 on (the official
    rule: both sides TF32) and are labelled tf32; fp32 rows keep TF32 off."""
    import torch
    dev = "cuda"
    if fw == "truestar":
        import bench_lumen_gemm as BLG   # sibling: the official schedule lists and tuners
        from truestar.lumen import gemm as LG
        from truestar.lumen import gemm_f32 as G32
    try:
        for lab, prec, kind, M, N, K, dt, bl in ts_rows():
            if rows_filter and rows_filter not in lab:
                continue
            fused = kind == "mlp"
            tf32 = prec == "tf32"
            torch.backends.cuda.matmul.allow_tf32 = tf32
            torch.backends.cudnn.allow_tf32 = tf32
            a_np, b_np, v_np = np_inputs(M, N, K, bl, bias=fused)
            tdt = getattr(torch, dt)
            a = torch.from_numpy(a_np).to(dev, tdt)
            b = torch.from_numpy(b_np).to(dev, tdt)            # [K,N] for kn, [N,K] for nk
            bkn = b if bl == "kn" else b.t()
            v = torch.from_numpy(v_np).to(dev, tdt) if fused else None
            r = min(CHECK_ROWS, M)
            a64, b64 = a[:r].double().cpu().numpy(), bkn.double().cpu().numpy()
            v64 = v.double().cpu().numpy() if fused else None
            ck = lambda o, a64=a64, b64=b64, v64=v64, r=r: rel_block(  # noqa: E731
                o[:r].double().cpu().numpy(), a64, b64, v64, fused)
            targs = (a, bkn, v) if fused else (a, bkn)
            sides = {}
            if fw == "torch":
                if fused:
                    def ref(x, y, z):
                        return torch.relu(torch.addmm(z, x, y))
                    desc = "torch.relu(torch.addmm(bias, a, w.T)) (cuBLAS)"
                else:
                    def ref(x, y):
                        return torch.matmul(x, y)
                    desc = "torch.matmul (cuBLAS)"
                desc += "; TF32 on" if tf32 else ("; TF32 off" if dt == "float32" else "")
                sides["cublas"] = (lambda ref=ref, targs=targs: ref(*targs), desc)
                sides["compile_max_autotune"] = ("compile", ref, targs)
            elif prec == "half":
                o_buf = torch.empty(M, N, device=dev, dtype=tdt)
                cfg, _tried, _bits = BLG.lumen_tune(a, b, bl, o_buf)
                sides["lumen"] = (lambda a=a, b=b, bl=bl, cfg=cfg, o_buf=o_buf:
                                  LG.matmul(a, b, b_layout=bl, config=cfg, out=o_buf),
                                  f"truestar.lumen.gemm.matmul config {cfg} (bench_lumen_gemm.lumen_tune)")
            else:
                lk, lp = ("fma", "strict") if prec == "fp32" else ("tf32", "tf32")
                o_buf = torch.empty(M, N, device=dev)

                def run(cfg, a=a, b=b, bl=bl, lp=lp, v=v, fused=fused, o_buf=o_buf):
                    return G32.matmul(a, b, b_layout=bl, precision=lp, bias=v, relu=fused, config=cfg, out=o_buf)
                cfg, _tried, _bits = BLG.lumen_tune32(lk, run, o_buf, M, N, K)
                sides["lumen"] = (lambda run=run, cfg=cfg: run(cfg),
                                  f"truestar.lumen.gemm_f32.matmul precision {lp} config {cfg} "
                                  f"(bench_lumen_gemm.lumen_tune32)" + ("; mlp epilogue fused" if fused else ""))
            time_sides(torch, out, "ts", lab, sides, ck, targs, **({"tf32": True} if tf32 else {}))
            del a, b, bkn, v, sides
            torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")


def tune_lumen_f32out(LG, BLG, a, b, o_buf):
    """Fastest official Lumen schedule for a float32 output (the official tuner times the operand dtype
    output only); every schedule must give the same bits."""
    import time
    import torch
    best, bits = None, None
    for cfg in BLG.LUMEN_CANDIDATES:
        try:
            LG.matmul(a, b, b_layout="kn", out_dtype="float32", config=cfg, out=o_buf)
        except Exception:  # noqa: BLE001
            continue
        torch.cuda.synchronize()
        bv = o_buf.view(torch.int32).clone()
        if bits is None:
            bits = bv
        elif not torch.equal(bits, bv):
            raise RuntimeError(f"Lumen schedules disagree bitwise: {cfg}")
        fn = lambda cfg=cfg: LG.matmul(a, b, b_layout="kn", out_dtype="float32", config=cfg, out=o_buf)  # noqa: E731
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        t = time.perf_counter() - t0
        if best is None or t < best[1]:
            best = (cfg, t)
    return best[0]


def main():
    if C.orchestrating(sys.argv):     # the gate pass: every framework, one result file
        sys.exit(C.orchestrate(os.path.abspath(__file__), sys.argv[1:]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", required=True, choices=["torch", "jax", "truestar"])
    ap.add_argument("--sets", default="ts,pt,jx")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="")
    a = ap.parse_args()
    sets = set(a.sets.split(","))
    out = C.Out(a.out, "S5", a.framework)
    if a.framework == "jax":
        run_jax(out, sets, a.rows)
    else:
        run_torch_like(out, a.framework, sets, a.rows)


if __name__ == "__main__":
    main()
