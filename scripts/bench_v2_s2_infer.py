"""Scoring v2, group S2, inference rows (kind infer): Truestar, PyTorch and JAX in one gate pass.

    PYTHONPATH=src python scripts/bench_run.py --result OUT/v2_S2_infer.json -- \\
        scripts/bench_v2_s2_infer.py --out OUT/v2_S2_infer.json [--sets ts,pt,jx] [--rows substr,...]
    python scripts/bench_v2_s2_infer.py --framework torch|jax|truestar --sets ts,pt,jx --out FILE.jsonl

Rows:

  ts  S2_gapinfer mlp infer_fp32        scripts/bench_gapinfer.py fair rows (fairbench fb_models): MLP
      S2_gapinfer resnet18 infer_bf16   1024-4096-4096-1024 GELU tanh batch 512 float32 (TF32 off);
                                        resnet18 batch 32 at 224 bfloat16, BN eval, channels_last on the
                                        torch side. PyTorch sides as that script builds them (eager,
                                        eager_graph with bench_gapinfer.eager_graph, compile_maxat:
                                        torch.compile max-autotune); Truestar compile_program at the
                                        row's dtype, automatic graphs (truestar) and cp.graphed()
                                        (truestar_graph). JAX: jit (jit).
  pt  S2_pt convnext_tiny infer bf16 B32 224, S2_pt mobilenet_v3_large infer bf16 B64 224 (depthwise
      convolutions), jx  S2_jx convnext_tiny infer bf16 B64 224: bfloat16 weights and activations on
      every side. torch channels_last: eager_cl, eager_graph_cl (the eager forward captured into one
      CUDA graph), compile_default_cl, compile_max_autotune_cl, compile_max_autotune_no_cudagraphs_cl;
      Truestar compile_program(..., "bfloat16"), truestar and truestar_graph; JAX jit NHWC (jit).

Weights and inputs: bench_v2_s2s7a8_prep.py files (gap_* exactly as bench_gapinfer.py row_jax exports
them; s2_convnext_* and s2_mobilenet_b64 with bf16 rounded weights). Every side is timed by
bench_v2_common.timed (gate case first, rounds 5 x reps 5).
"""

from __future__ import annotations

import copy
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_v2_common as C  # noqa: E402  (Out.row writes each side's "raw" round values and its preflight)
import bench_v2_s2s7a8_common as K  # noqa: E402
import bench_v2_s2s7a8_prep as P  # noqa: E402

GROUP = "S2"
PREP = ("gap", "pt")


def gap_label(w, cfg):
    return f"S2_gapinfer {w} {cfg}"


def gap_rows(sets, rows):
    return [(w, c) for w, c in K.GAP_ROWS if "ts" in sets and K.want(rows, gap_label(w, c))]


# ============================================================================= JAX
def run_jax(out, sets, rows):
    import jax
    import jax.numpy as jnp
    from jax import lax
    import bench_v2_s2s7a8_jax as J
    HI = lax.Precision.HIGHEST
    base = {"jit": True, "layout": "NHWC", "XLA_FLAGS": os.environ.get("XLA_FLAGS", ""), "xla": "defaults"}
    for w, cfg in gap_rows(sets, rows):
        def build(w=w, cfg=cfg):
            d = P.load(f"gap_{w}__{cfg}")
            if w == "mlp":
                p = J.load_params(d)
                x = jnp.asarray(np.asarray(d["in_0"], np.float32))

                def f(p, x):
                    h = jax.nn.gelu(J.linear(x, p, "fc1", HI), approximate=True)
                    h = jax.nn.gelu(J.linear(h, p, "fc2", HI), approximate=True)
                    return J.linear(h, p, "fc3", HI)
            else:
                p = J.load_params(d, dtype=jnp.bfloat16)
                x = jnp.asarray(J.nchw_to_nhwc(np.asarray(d["in_0"], np.float32)), jnp.bfloat16)

                def f(p, x):
                    return J.resnet(p, x)
            jf = jax.jit(f)
            return (lambda: jf(p, x)), {"rel_err_vs_f64": J.rel_err(jf(p, x), d["ref_out"])}
        fl = ({**base, "precision": "highest", "dtype": "float32"} if w == "mlp"
              else {**base, "dtype": "bfloat16 weights and activations", "bn": "eval"})
        K.run_side(out, "ts", gap_label(w, cfg), "jit", build, C.jax_sync, flags=fl)
    for set_, label, data, arch, _kind, _B in K.model_rows("infer", sets, rows):
        def build(data=data, arch=arch):
            d = P.load(data)
            fwd = {"convnext_tiny": J.convnext, "mobilenet_v3_large": J.mobilenet_v3_large}[arch]
            x = jnp.asarray(J.nchw_to_nhwc(np.asarray(d["x"], np.float32)), jnp.bfloat16)
            p = J.load_params(d, dtype=jnp.bfloat16)
            jf = jax.jit(lambda p, x: fwd(p, x))
            return (lambda: jf(p, x)), {"rel_err_first2_vs_f64": J.rel_err(jf(p, x)[:2], d["ref2"])}
        K.run_side(out, set_, label, "jit", build, C.jax_sync,
                   flags={**base, "dtype": "bfloat16 weights and activations (cuDNN fp32 accumulate)"})


# ============================================================================= torch
def run_torch(out, sets, rows):
    import torch
    import bench_gapinfer as BG
    import fb_models as M          # scripts/fairbench (bench_gapinfer puts it on the path)
    for w, cfg in gap_rows(sets, rows):
        BG.pin_fp32()
        label = gap_label(w, cfg)
        bf = M.is_bf16(cfg)
        dt = torch.bfloat16 if bf else torch.float32
        m64, ins64, _target = M.build(w, cfg)
        ref = torch.from_numpy(np.asarray(P.load(f"gap_{w}__{cfg}")["ref_out"]))
        m = copy.deepcopy(m64).to(dt).cuda().eval()
        xs = [t.to("cuda", dt) for t in ins64]
        if w == "resnet18":
            m = m.to(memory_format=torch.channels_last)
            xs = [x.contiguous(memory_format=torch.channels_last) for x in xs]

        def fwd(m=m, xs=xs):
            with torch.no_grad():
                return m(*xs)
        fl = {"script": "bench_gapinfer.py fair_row", "dtype": str(dt), "tf32": False,
              **({"memory_format": "channels_last"} if w == "resnet18" else {})}
        K.run_side(out, "ts", label, "eager", lambda fwd=fwd, ref=ref: (fwd, {"rel_err_vs_f64": BG.rel_err(fwd(), ref)}),
                   C.torch_sync, flags=fl)
        K.run_side(out, "ts", label, "eager_graph", lambda fwd=fwd: BG.eager_graph(fwd), C.torch_sync,
                   flags={**fl, "cuda_graph": "bench_gapinfer.eager_graph"})

        def build_c(m=m, xs=xs, ref=ref):
            K.fresh_compile()
            cm = torch.compile(m, mode="max-autotune")

            def cfwd():
                with torch.no_grad():
                    return cm(*xs)
            o = cfwd().clone()
            cfwd()
            return cfwd, {"rel_err_vs_f64": BG.rel_err(o, ref)}
        K.run_side(out, "ts", label, "compile_maxat", build_c, C.torch_sync, flags={**fl, "torch.compile": "max-autotune"})
        del m, xs
        K.free_cuda()
    K.pin_flags()
    flags0 = {"cudnn.benchmark": True, "tf32": False}
    for set_, label, data, arch, _kind, _B in K.model_rows("infer", sets, rows):
        d = P.load(data)
        m = K.tv_model(arch, d).to("cuda", torch.bfloat16).to(memory_format=torch.channels_last)
        x = torch.from_numpy(np.array(d["x"])).to("cuda", torch.bfloat16).contiguous(memory_format=torch.channels_last)
        ref2 = d["ref2"]

        def eager(m=m, x=x):
            with torch.no_grad():
                return m(x)
        fl = {**flags0, "dtype": "bf16 weights and activations", "memory_format": "channels_last"}
        K.run_side(out, set_, label, "eager_cl",
                   lambda eager=eager: (eager, {"rel_err_first2_vs_f64": K.rel_t(eager()[:2], ref2)}),
                   C.torch_sync, flags=fl)
        K.run_side(out, set_, label, "eager_graph_cl", lambda eager=eager: BG.eager_graph(eager), C.torch_sync,
                   flags={**fl, "cuda_graph": "the eager forward captured into one CUDA graph (bench_gapinfer.eager_graph)"})
        for mode in ("default", "max-autotune", "max-autotune-no-cudagraphs"):
            def build(mode=mode, m=m, x=x):
                K.fresh_compile()
                cm = torch.compile(m, mode=mode)

                def cf():
                    with torch.no_grad():
                        return cm(x)
                o = cf().clone()
                cf()
                return cf, {"rel_err_first2_vs_f64": K.rel_t(o[:2], ref2)}
            K.run_side(out, set_, label, "compile_" + mode.replace("-", "_") + "_cl", build, C.torch_sync,
                       flags={**fl, "torch.compile": mode})
        del m, x
        K.fresh_compile()
        K.free_cuda()


# ============================================================================= truestar
def run_truestar(out, sets, rows):
    import torch
    import bench_gapinfer as BG
    import fb_models as M
    from truestar import ir
    from truestar.compiler import compile_program
    for w, cfg in gap_rows(sets, rows):
        BG.pin_fp32()
        label = gap_label(w, cfg)
        bf = M.is_bf16(cfg)
        dt = torch.bfloat16 if bf else torch.float32
        m64, ins64, _target = M.build(w, cfg)
        ref = torch.from_numpy(np.asarray(P.load(f"gap_{w}__{cfg}")["ref_out"]))
        fl = {"script": "bench_gapinfer.py fair_row", "path": f"compile_program(prog, 'cuda', "
              f"'{'bfloat16' if bf else 'float32'}')"}
        state = {}

        def build_ts(w=w, cfg=cfg, m64=m64, ins64=ins64, dt=dt, bf=bf, ref=ref):
            prog = ir.import_module(copy.deepcopy(m64).float().eval(), tuple(t.float() for t in ins64),
                                    name=f"{w}_{cfg}")
            cp = compile_program(prog, "cuda", "bfloat16" if bf else "float32")
            lst = [t.to("cuda", dt) for t in ins64]
            o1 = cp(lst)[0].clone()          # verified first call
            o2 = cp(lst)[0].clone()
            o3 = cp(lst)[0].clone()          # automatic graph replay from here on
            state.update(cp=cp, lst=lst)
            return (lambda: cp(lst)), {"rel_err_vs_f64": BG.rel_err(o1, ref),
                                       "bitwise_reruns": bool(torch.equal(o1, o2) and torch.equal(o1, o3)),
                                       "kernels": getattr(cp, "num_kernels", None)}
        K.run_side(out, "ts", label, "truestar", build_ts, C.torch_sync, flags=fl)

        def build_g():
            if "cp" not in state:
                raise RuntimeError("the truestar side of this row failed: no program to graph")
            gp = state["cp"].graphed()
            gp(state["lst"])
            gp(state["lst"])
            return lambda: gp(state["lst"])
        K.run_side(out, "ts", label, "truestar_graph", build_g, C.torch_sync, flags={**fl, "graph": "cp.graphed()"})
        state.clear()
        K.free_cuda()
    K.pin_flags()
    for set_, label, data, arch, _kind, _B in K.model_rows("infer", sets, rows):
        d = P.load(data)
        m32 = K.tv_model(arch, d)
        x32 = torch.from_numpy(np.array(d["x"]))
        fl = {"path": "ir.import_module(float32 module) + compile_program(prog, 'cuda', 'bfloat16')"}
        state = {}

        def build_ts(arch=arch, m32=m32, x32=x32, d=d):
            prog = ir.import_module(copy.deepcopy(m32), (x32.clone(),), name=f"{arch}_infer")   # at the row's batch
            cp = compile_program(prog, "cuda", "bfloat16")
            lst = [x32.to("cuda", torch.bfloat16)]
            o = cp(lst)[0].clone()
            cp(lst)
            cp(lst)
            state.update(cp=cp, lst=lst)
            return (lambda: cp(lst)), {"rel_err_first2_vs_f64": K.rel_t(o[:2], d["ref2"]),
                                       "kernels": getattr(cp, "num_kernels", None)}
        K.run_side(out, set_, label, "truestar", build_ts, C.torch_sync, flags=fl)

        def build_g():
            if "cp" not in state:
                raise RuntimeError("the truestar side of this row failed: no program to graph")
            gp = state["cp"].graphed()
            gp(state["lst"])
            gp(state["lst"])
            return lambda: gp(state["lst"])
        K.run_side(out, set_, label, "truestar_graph", build_g, C.torch_sync, flags={**fl, "graph": "cp.graphed()"})
        state.clear()
        K.free_cuda()


def main():
    if C.orchestrating(sys.argv):     # the gate pass: prep, then every framework, one result file
        K.prep_before_children(PREP)
        sys.exit(C.orchestrate(os.path.abspath(__file__), K.with_all_sets(sys.argv[1:])))
    a = K.child_args()
    out = C.Out(a.out, GROUP, a.framework)
    if a.framework != "jax":
        P.ensure(PREP)
    {"jax": run_jax, "torch": run_torch, "truestar": run_truestar}[a.framework](out, a.set_list, a.rows)


if __name__ == "__main__":
    main()
