"""Scoring v2, group S2, convolution backward rows (kind conv_backward): Truestar, cuDNN and JAX in one
gate pass.

    PYTHONPATH=src python scripts/bench_run.py --result OUT/v2_S2_conv.json -- \\
        scripts/bench_v2_s2_conv.py --out OUT/v2_S2_conv.json [--rows substr,...]
    python scripts/bench_v2_s2_conv.py --framework torch|jax|truestar --sets ts --out FILE.jsonl

Rows (ts only, 63): ``conv <mode> <kind> <layer>``, every distinct convolution of torchvision's resnet18
at 224 (scripts/bench_conv_bwd.py LAYERS), batch 16, kinds wgrad (11 layers) and dgrad (10, the stem has
no input gradient), modes fp32 (IEEE float32 on every side), tf32 (TF32 on every side: torch's cuBLAS
and cuDNN flags on, the native kernel with tf32=True, XLA Precision.DEFAULT) and bf16 (bfloat16 operands,
float32 accumulation). Every line carries ``mode``, so the tf32 rows are labelled tf32 for benchspec.

  truestar  scripts/bench_conv_bwd.py native_side: compiler/conv_bwd.py conv_weight_grad /
            conv_input_grad (side truestar)
  torch     bench_conv_bwd.py cudnn_side: aten.convolution_backward with one output asked for, cuDNN
            defaults (cudnn), benchmark on (cudnn_bench), deterministic with benchmark on (cudnn_det)
  jax       jit of jax.vjp of lax.conv_general_dilated with one cotangent, NHWC/HWIO (jit_nhwc) and
            NCHW/OIHW (jit_nchw); numpy normal inputs (seed 0)

Inputs of the Truestar and torch sides: bench_conv_bwd.make (torch generator, seed 0). Checks: each side
against float64 (bench_conv_bwd.truth) on the torch side; bilinearity <g, conv(x, w)> against
<dgrad, x> or <wgrad, w> on the JAX side. Every side is timed by bench_v2_common.timed (gate case
first, rounds 5 x reps 5), the precision flags of the row's mode set before its gate case.
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_v2_common as C  # noqa: E402  (Out.row writes each side's "raw" round values and its preflight)
import bench_v2_s2s7a8_common as K  # noqa: E402

GROUP = "S2"
PREP = ()


def rows_of(sets, rows):
    return [r for r in K.conv_rows() if "ts" in sets and K.want(rows, r[0])]


# ============================================================================= JAX
def run_jax(out, sets, rows):
    import jax
    import jax.numpy as jnp
    from jax import lax
    HI = lax.Precision.HIGHEST
    base = {"jit": True, "XLA_FLAGS": os.environ.get("XLA_FLAGS", ""), "xla": "defaults"}
    rng = np.random.default_rng(0)
    for label, mode, kind, (name, Cin, Cout, k, s, pd, H, _n) in rows_of(sets, rows):
        prec = {"fp32": HI, "tf32": lax.Precision.DEFAULT, "bf16": None}[mode]
        dt = jnp.bfloat16 if mode == "bf16" else jnp.float32
        OH = (H + 2 * pd - k) // s + 1
        xn = rng.standard_normal((K.CONV_BATCH, H, H, Cin), dtype=np.float32)
        gn = rng.standard_normal((K.CONV_BATCH, OH, OH, Cout), dtype=np.float32)
        wn = (rng.standard_normal((k, k, Cin, Cout), dtype=np.float32) / np.sqrt(Cin * k * k)).astype(np.float32)
        for layout in ("NHWC", "NCHW"):
            def build(layout=layout, xn=xn, gn=gn, wn=wn, s=s, pd=pd, prec=prec, dt=dt, kind=kind):
                if layout == "NHWC":
                    dn = ("NHWC", "HWIO", "NHWC")
                    xa, ga, wa = xn, gn, wn
                else:
                    dn = ("NCHW", "OIHW", "NCHW")
                    xa, ga, wa = xn.transpose(0, 3, 1, 2), gn.transpose(0, 3, 1, 2), wn.transpose(3, 2, 0, 1)
                x, g, wt = jnp.asarray(xa, dt), jnp.asarray(ga, dt), jnp.asarray(wa, dt)

                def fwd(x, w):
                    return lax.conv_general_dilated(x, w, (s, s), [(pd, pd), (pd, pd)], dimension_numbers=dn,
                                                    precision=prec)
                if kind == "wgrad":
                    f = jax.jit(lambda x, g, w: jax.vjp(lambda w_: fwd(x, w_), w)[1](g)[0])
                else:
                    f = jax.jit(lambda x, g, w: jax.vjp(lambda x_: fwd(x_, w), x)[1](g)[0])
                r = np.asarray(f(x, g, wt), np.float64)
                # bilinearity: <g, conv(x, w)> == <dgrad, x> == <wgrad, w> (float64 on the host)
                y64 = np.asarray(jax.jit(lambda x_, w_: lax.conv_general_dilated(
                    x_.astype(jnp.float32), w_.astype(jnp.float32), (s, s), [(pd, pd), (pd, pd)],
                    dimension_numbers=dn, precision=HI))(x, wt), np.float64)
                lhs = float(np.sum(np.asarray(g, np.float64) * y64))
                rhs = float(np.sum(r * np.asarray(wt if kind == "wgrad" else x, np.float64)))
                chk = {"bilinear_rel_diff": abs(lhs - rhs) / max(abs(lhs), 1e-30), "out_absmax": float(np.abs(r).max())}
                return (lambda: f(x, g, wt)), chk
            K.run_side(out, "ts", label, f"jit_{layout.lower()}", build, C.jax_sync, mode=mode,
                       flags={**base, "layout": layout, "precision": str(prec), "dtype": str(np.dtype(dt)),
                              "op": "jax.vjp of lax.conv_general_dilated, one cotangent"})


# ============================================================================= torch and truestar
def run_torch_like(out, sets, rows, fw):
    import torch
    import bench_conv_bwd as BC
    sides = ((("cudnn", False, False), ("cudnn_bench", True, False), ("cudnn_det", True, True)) if fw == "torch"
             else (("truestar", None, None),))
    for label, mode, kind, layer in rows_of(sets, rows):
        try:
            x, g, w, geo = BC.make(layer, K.CONV_BATCH, mode)
            ref = BC.truth(kind, x, g, w, geo)
        except Exception as e:  # noqa: BLE001 (the inputs could not be built: every side of the row fails)
            for side, _b, _d in sides:
                out.row("ts", label, K.CLS, side, error=f"{type(e).__name__}: {e}", mode=mode)
            continue
        for side, bench, det in sides:
            def build(side=side, bench=bench, det=det):
                if side == "truestar":
                    BC.flags(mode)          # the torch flags of the mode, recorded by the gate case
                    f = BC.native_side(kind, mode, x, g, w, geo)
                    o1 = f().clone()
                    o2 = f()
                    return f, {"rel_err_vs_f64": BC.err(o1, ref), "bitwise_repeat": bool(torch.equal(o1, o2))}
                f = BC.cudnn_side(kind, mode, x, g, w, geo, bench, det)
                e = BC.err(f(), ref)        # sets the side's flags (cudnn_side sets them on every call)
                return f, {"rel_err_vs_f64": e}
            fl = {"script": "bench_conv_bwd.py " + ("native_side" if side == "truestar" else "cudnn_side"),
                  "tf32": mode == "tf32", "cudnn.benchmark": bool(bench), "cudnn.deterministic": bool(det),
                  "batch": K.CONV_BATCH}
            K.run_side(out, "ts", label, side, build, C.torch_sync, mode=mode, flags=fl)
        BC.flags("fp32")
        del x, g, w, ref
        K.free_cuda()


def main():
    if C.orchestrating(sys.argv):     # the gate pass: every framework, one result file
        sys.exit(C.orchestrate(os.path.abspath(__file__), K.with_all_sets(sys.argv[1:])))
    a = K.child_args()
    out = C.Out(a.out, GROUP, a.framework)
    if a.framework == "jax":
        run_jax(out, a.set_list, a.rows)
    else:
        run_torch_like(out, a.set_list, a.rows, a.framework)


if __name__ == "__main__":
    main()
