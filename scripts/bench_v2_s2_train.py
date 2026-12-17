"""Scoring v2, group S2, training rows (kind train): Truestar, PyTorch and JAX in one gate pass.

    PYTHONPATH=src python scripts/bench_run.py --result OUT/v2_S2_train.json -- \\
        scripts/bench_v2_s2_train.py --out OUT/v2_S2_train.json [--sets ts,pt,jx] [--rows substr,...]
    python scripts/bench_v2_s2_train.py --framework torch|jax|truestar --sets ts,pt,jx --out FILE.jsonl

Rows (one training step each: forward, cross entropy, backward, SGD momentum 0.9 lr 1e-3; batch norm in
eval form on every side, the suite's training convention: Truestar imports inference graphs):

  ts  S2_train resnet18 B16 SGD fp32   scripts/bench_train.py --model resnet18 --batch 16 --opt sgd, IEEE
      float32. Truestar and PyTorch sides are that script's own builders (make_case, TruestarStep,
      torch_step, eager_graph_step): truestar, graph (one CUDA graph); eager, eager_graph, compile
      (torch.compile default), autotune (max-autotune). JAX: plain jax step, precision highest, params
      and momentum donated (jit_donate).
  pt  S2_pt resnet50 train bf16 B32 224, jx  S2_jx resnet50 train bf16 B64 224: bfloat16 compute, float32
      master weights, channels_last on the torch side. torch: torch.autocast bf16, fused SGD; sides
      eager_cl, eager_graph_cl (the whole eager step captured into one CUDA graph, autocast cache off,
      scripts/bench_train.py eager_graph_step), compile_default_cl, compile_max_autotune_cl (the optimizer
      step compiled too). Truestar: build_train_step(amp=AutocastPolicy.cuda(bfloat16)) +
      CompiledTrainStep, graph off (truestar) and on (truestar_graph). JAX: params cast to bf16 inside
      the step, float32 loss and update, donated (jit_donate).

Weights and inputs: bench_v2_s2s7a8_prep.py files (s2_train_resnet18 from bench_train.make_case with its
seeds; s2_resnet50_b32 / _b64), so every framework runs the same numbers. Every side is timed by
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
PREP = ("s2ts", "pt")
LR = K.LR


# ============================================================================= JAX
def run_jax(out, sets, rows):
    import jax
    import jax.numpy as jnp
    from jax import lax
    import bench_v2_s2s7a8_jax as J
    HI = lax.Precision.HIGHEST
    base = {"jit": True, "layout": "NHWC", "XLA_FLAGS": os.environ.get("XLA_FLAGS", ""), "xla": "defaults"}

    def train_build(name, bf16):
        def build():
            d = P.load(name)
            p = J.load_params(d)            # float32 master weights
            lay = J.resnet_layout(p)
            train = {k: v for k, v in p.items() if "running_" not in k}
            frozen = {k: v for k, v in p.items() if "running_" in k}
            x = jnp.asarray(J.nchw_to_nhwc(np.asarray(d["x"], np.float32)), jnp.bfloat16 if bf16 else jnp.float32)
            y = jnp.asarray(d["y"].astype(np.int32))

            def loss(tr, fr, x, y):
                q = {**tr, **fr}
                if bf16:
                    q = jax.tree.map(lambda t: t.astype(jnp.bfloat16), q)
                    return J.cross_entropy(J.resnet(q, x, layout=lay), y)
                return J.cross_entropy(J.resnet(q, x, precision=HI, layout=lay), y)

            def step(tr, buf, fr, x, y):
                l, g = jax.value_and_grad(loss)(tr, fr, x, y)
                tr, buf = J.sgd_momentum(tr, g, buf, LR, 0.9)
                return tr, buf, l
            fs = jax.jit(step, donate_argnums=(0, 1))
            st = [train, jax.tree.map(jnp.zeros_like, train)]
            t2, b2, l0 = fs(st[0], st[1], frozen, x, y)
            st[:] = [t2, b2]
            chk = {"first_loss": float(l0)}
            if "ref_loss" in d.files:
                ref = float(d["ref_loss"])
                chk.update(ref_loss_f64=ref, rel_err_loss=abs(float(l0) - ref) / abs(ref))

            def call():
                a, b, l = fs(st[0], st[1], frozen, x, y)
                st[:] = [a, b]
                return l
            return call, chk
        return build

    if "ts" in sets and K.want(rows, K.TRAIN_TS):
        K.run_side(out, "ts", K.TRAIN_TS, "jit_donate", train_build("s2_train_resnet18", False), C.jax_sync,
                   flags={**base, "precision": "highest", "donate": "params, momentum",
                          "bn": "eval form (running stats), BN affine trained", "optimizer": "plain jax SGD momentum 0.9"})
    for set_, label, data, _arch, _kind, _B in K.model_rows("train", sets, rows):
        K.run_side(out, set_, label, "jit_donate", train_build(data, True), C.jax_sync,
                   flags={**base, "dtype": "bf16 compute, fp32 master weights and update, fp32 loss",
                          "donate": "params, momentum", "optimizer": "plain jax SGD momentum 0.9"})


# ============================================================================= torch
def amp_module(m):
    """``m`` run under torch.autocast bfloat16 with the autocast weight cache off (a CUDA graph capture
    must not keep cast copies made outside it), logits returned in float32 for the loss."""
    import torch

    class AutocastBF16(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                return self.inner(x).float()
    return AutocastBF16(m)


def run_torch(out, sets, rows):
    import torch
    import torch.nn.functional as F
    import bench_train as BT
    K.pin_flags()
    if "ts" in sets and K.want(rows, K.TRAIN_TS):
        torch.manual_seed(0)
        model, _ex, x, y, _tl, loss_fn = BT.make_case("resnet18", 16)
        x, y = x.cuda(), y.cuda()
        ref = float(P.load("s2_train_resnet18")["ref_loss"])
        fl = {"script": "bench_train.py torch_step / eager_graph_step", "optimizer": "SGD fused momentum 0.9",
              "tf32": False, "cudnn.benchmark": True, "bn": "eval form"}
        for side, mode in (("eager", None), ("compile", "default"), ("autotune", "max-autotune")):
            def build(mode=mode):
                K.fresh_compile()
                f, _m, _o = BT.torch_step(model, x, y, loss_fn, "sgd", mode)
                l0 = float(f())
                return f, {"first_loss": l0, "ref_loss_f64": ref}
            K.run_side(out, "ts", K.TRAIN_TS, side, build, C.torch_sync,
                       flags={**fl, **({"torch.compile": mode} if mode else {})})
            K.free_cuda()

        def build_graph():
            K.fresh_compile()
            f, _m, _o, warm = BT.eager_graph_step(model, x, y, loss_fn, "sgd")
            return f, {"warm_steps_before_capture": warm, "loss_after_warm": float(f())}
        K.run_side(out, "ts", K.TRAIN_TS, "eager_graph", build_graph, C.torch_sync,
                   flags={**fl, "cuda_graph": "whole step (forward, loss, backward, fused SGD) in one graph"})
        K.free_cuda()
    flags0 = {"cudnn.benchmark": True, "tf32": False}
    for set_, label, data, arch, _kind, _B in K.model_rows("train", sets, rows):
        d = P.load(data)
        m32 = K.tv_model(arch, d)
        y = torch.from_numpy(np.array(d["y"])).cuda()
        x = torch.from_numpy(np.array(d["x"])).cuda().contiguous(memory_format=torch.channels_last)
        fl = {**flags0, "amp": "torch.autocast bf16", "memory_format": "channels_last",
              "optimizer": "SGD fused momentum 0.9", "bn": "eval form"}
        for mode in (None, "default", "max-autotune"):
            def build(mode=mode):
                K.fresh_compile()
                m = copy.deepcopy(m32).cuda().eval().to(memory_format=torch.channels_last)
                opt = torch.optim.SGD(m.parameters(), lr=LR, momentum=0.9, fused=True)

                def fwd_loss(x, y, m=m):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        return F.cross_entropy(m(x), y)
                ff = fwd_loss if mode is None else torch.compile(fwd_loss, mode=mode)
                ostep = opt.step if mode is None else torch.compile(opt.step, mode=mode)

                def step():
                    loss = ff(x, y)
                    loss.backward()
                    ostep()
                    opt.zero_grad(set_to_none=True)
                    return loss
                return step, {"first_loss": float(step())}
            side = "eager_cl" if mode is None else "compile_" + mode.replace("-", "_") + "_cl"
            K.run_side(out, set_, label, side, build, C.torch_sync,
                       flags={**fl, **({"torch.compile": mode} if mode else {})})
            K.free_cuda()

        def build_graph():
            K.fresh_compile()
            wrapped = amp_module(copy.deepcopy(m32).to(memory_format=torch.channels_last))
            f, _m, _o, warm = BT.eager_graph_step(wrapped, x, y, F.cross_entropy, "sgd")
            return f, {"warm_steps_before_capture": warm, "loss_after_warm": float(f())}
        K.run_side(out, set_, label, "eager_graph_cl", build_graph, C.torch_sync,
                   flags={**fl, "autocast_cache": False,
                          "cuda_graph": "whole step (forward, loss, backward, fused SGD) in one graph, "
                                        "bench_train.py eager_graph_step"})
        K.free_cuda()


# ============================================================================= truestar
def run_truestar(out, sets, rows):
    import torch
    from torch.export import Dim
    import bench_train as BT
    K.pin_flags()
    if "ts" in sets and K.want(rows, K.TRAIN_TS):
        torch.manual_seed(0)
        model, ex, x, y, tloss, _lf = BT.make_case("resnet18", 16)
        x, y = x.cuda(), y.cuda()
        ref = float(P.load("s2_train_resnet18")["ref_loss"])
        for side, graph in (("truestar", False), ("graph", True)):
            def build(graph=graph):
                ts = BT.TruestarStep(model, ex, x, y, tloss, "sgd", graph=graph)
                l0 = float(ts())             # the checked first call
                if graph:
                    for _ in range(3):       # warmup, capture and its verified replay (bench_train.py)
                        ts()
                torch.cuda.synchronize()
                return ts, {"first_loss": l0, "ref_loss_f64": ref, "build_s": round(ts.build_s, 2),
                            "compile_s": round(ts.compile_s, 2)}
            K.run_side(out, "ts", K.TRAIN_TS, side, build, C.torch_sync,
                       flags={"script": "bench_train.py TruestarStep", "graph": graph, "optimizer": "T.SGD(1e-3, momentum=0.9)",
                              "tf32": False})
            K.free_cuda()
    from truestar import ir, train as T
    from truestar.train.compiled import CompiledTrainStep
    for set_, label, data, arch, _kind, _B in K.model_rows("train", sets, rows):
        d = P.load(data)
        m32 = K.tv_model(arch, d)
        x32 = torch.from_numpy(np.array(d["x"]))
        y = torch.from_numpy(np.array(d["y"])).cuda()
        x = x32.cuda()
        for graph in (False, True):
            def build(graph=graph):
                prog = ir.import_module(copy.deepcopy(m32).eval(), (x32[:2].clone(),),
                                        dynamic_shapes=({0: Dim("B", max=1024)},))
                stp = T.build_train_step(prog, T.CrossEntropy(), T.SGD(LR, momentum=0.9), params=m32,
                                         amp=T.AutocastPolicy.cuda(torch.bfloat16))
                cs = CompiledTrainStep(stp, "cuda", graph=graph)
                l0 = float(cs(x, y, lr=LR)[0])
                if graph:
                    for _ in range(3):
                        cs(x, y, lr=LR)
                torch.cuda.synchronize()
                return (lambda: cs(x, y, lr=LR)[0]), {"first_loss": l0}
            K.run_side(out, set_, label, "truestar_graph" if graph else "truestar", build, C.torch_sync,
                       flags={"path": "build_train_step(amp=AutocastPolicy.cuda(bfloat16)) + CompiledTrainStep",
                              "graph": graph, "optimizer": "T.SGD(1e-3, momentum=0.9)", "bn": "eval form"})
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
