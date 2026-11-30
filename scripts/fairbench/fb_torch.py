"""One (workload, config, tool, phase) of the fair benchmark in its own process: PyTorch or Truestar.

    python fb_torch.py --workload mlp --cfg infer_fp32 --tool truestar --phase cold --data D --out J

Phases: ``cold`` (fresh cache directories, set by the orchestrator; compile, first call, then the
timed rounds) and ``warm`` (the same cache directories again in a new process; compile and first
call only, no timing). Nothing measured in one process is reused by another.
"""

from __future__ import annotations

import time

T_PROC = time.perf_counter()

import argparse  # noqa: E402
import copy  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fb_common as C  # noqa: E402

T0 = time.perf_counter()
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

IMPORT_TORCH_S = time.perf_counter() - T0

import fb_models as M  # noqa: E402

TOOLS = {
    "mlp": ["eager", "eager_graph", "compile_default", "compile_maxat", "truestar", "truestar_graph"],
    "tel": ["eager", "eager_graph", "compile_default", "compile_maxat", "truestar", "truestar_graph"],
    "resnet18": ["eager", "eager_graph", "compile_default", "compile_maxat", "truestar", "truestar_graph"],
    "decode": ["eager", "eager_graph", "compile_default", "compile_maxat", "truestar", "truestar_graph"],
    "kvattn": ["sdpa_efficient", "sdpa_cudnn", "sdpa_math", "sdpa_flash", "compile_maxat", "truestar",
               "truestar_kvq_int8"],
    "matmul": ["eager", "compile_default", "compile_maxat", "truestar"],
    "attn": ["sdpa_efficient", "sdpa_cudnn", "sdpa_math", "sdpa_flash", "flex_default", "flex_maxat",
             "compile_maxat", "truestar"],
}


def pin(cfg):
    tf32 = cfg.startswith("tf32")
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    torch.backends.cudnn.benchmark = True
    b = torch.backends
    return {"cuda.matmul.allow_tf32": b.cuda.matmul.allow_tf32, "cudnn.allow_tf32": b.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cudnn.benchmark": b.cudnn.benchmark,
            "fp16_reduced_precision_reduction": b.cuda.matmul.allow_fp16_reduced_precision_reduction,
            "bf16_reduced_precision_reduction": b.cuda.matmul.allow_bf16_reduced_precision_reduction}


def sync():
    torch.cuda.synchronize()


_BUF = None


def flush():
    global _BUF
    if _BUF is None:
        _BUF = torch.empty(32 * 1024 * 1024, dtype=torch.float32, device="cuda")    # 128 MiB > 48 MiB L2
    _BUF.zero_()


def event_timer(call):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    call()
    e.record()
    e.synchronize()
    return s.elapsed_time(e)


def to64(t):
    if isinstance(t, (tuple, list)):
        t = t[0]
    return t.detach().to("cpu", torch.float64).numpy()


def dev(t, dt):
    return t.to("cuda", dt) if t.is_floating_point() else t.to("cuda")


def sdpa_backend(name):
    from torch.nn.attention import SDPBackend
    return {"efficient": SDPBackend.EFFICIENT_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION,
            "math": SDPBackend.MATH, "flash": SDPBackend.FLASH_ATTENTION}[name]


# ----------------------------------------------------------------------------- tools


class Run:
    """Holds what one tool needs: ``call`` (one timed step), ``first`` (the first call, returns the
    output used for errors) and compile time parts."""

    def __init__(self):
        self.info = {}


def torch_tool(workload, cfg, tool, m64, ins64, target):
    import torch.nn as nn  # noqa: F401
    dt = torch.bfloat16 if M.is_bf16(cfg) else torch.float32
    train = cfg.startswith("train")
    R = Run()
    t0 = time.perf_counter()
    if workload == "decode":
        m = M.DecodeBlockInplace()
        m.load_state_dict(m64.state_dict())
    else:
        m = copy.deepcopy(m64)
    m = m.to("cuda", dt)
    if workload == "resnet18" and not train and tool.startswith(("eager", "compile")):
        m = m.to(memory_format=torch.channels_last)     # PyTorch's recommended conv layout
    xs = [dev(t, dt) for t in ins64]
    if workload == "resnet18" and tool.startswith(("eager", "compile")):
        xs = [xs[0].contiguous(memory_format=torch.channels_last)]
    y = (dev(target, dt) if target.is_floating_point() else target.to("cuda")) if target is not None else None

    if workload in ("attn", "kvattn") and tool.startswith("sdpa_"):
        from torch.nn.attention import sdpa_kernel
        be = sdpa_backend(tool.split("_", 1)[1])
        kw = {"is_causal": True} if workload == "attn" else {"enable_gqa": True}

        def fwd():
            with sdpa_kernel([be]):
                return F.scaled_dot_product_attention(*xs, **kw)
        R.call = fwd
        R.first = fwd
        R.info["build_s"] = time.perf_counter() - t0
        return R
    if tool.startswith("flex"):
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        mode = "max-autotune" if tool == "flex_maxat" else "default"
        S = xs[0].shape[2]
        bm = create_block_mask(lambda b, h, qi, ki: qi >= ki, None, None, S, S, device="cuda")
        cf = torch.compile(flex_attention, mode=mode)
        R.call = lambda: cf(*xs, block_mask=bm)
        R.first = R.call
        R.info["build_s"] = time.perf_counter() - t0
        return R

    amp = tool.endswith("_amp")         # bf16 autocast forward and loss, float32 master weights
    if amp:
        tool = tool[:-4]
        R.info["amp"] = "torch.autocast cuda bfloat16"
    mode = {"compile_default": "default", "compile_maxat": "max-autotune"}.get(tool)
    fn = torch.compile(m, mode=mode) if mode else m
    if mode:
        R.info["compile_mode"] = mode

    if not train:
        def fwd():
            with torch.no_grad():
                return fn(*xs)
        if tool == "eager_graph":
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    fwd()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            tc = time.perf_counter()
            with torch.cuda.graph(g):
                static = fwd()
            sync()
            R.info["capture_s"] = time.perf_counter() - tc

            def replay():
                g.replay()
                return static
            R.call = replay
            R.first = replay
        else:
            if mode == "max-autotune":
                def call():
                    torch.compiler.cudagraph_mark_step_begin()
                    return fwd()
                R.call = call
            else:
                R.call = fwd
            R.first = R.call
        R.info["build_s"] = time.perf_counter() - t0
        return R

    # ---- train step: loss, backward, AdamW (lr 1e-3, betas 0.9 0.999, eps 1e-8, wd 0.01)
    params = list(m.parameters())
    kw = dict(lr=M.LR, betas=M.BETAS, eps=M.EPS, weight_decay=M.WD)
    if "sgd" in cfg:
        skw = dict(lr=M.SGD_LR, momentum=M.SGD_MOM)
        opt = torch.optim.SGD(params, fused=True, **skw) if tool == "eager" else             torch.optim.SGD(params, foreach=True, **skw)
    elif tool == "eager":
        opt = torch.optim.AdamW(params, fused=True, **kw)
    elif tool == "eager_graph":
        opt = torch.optim.AdamW(params, fused=True, capturable=True, **kw)
    else:
        opt = torch.optim.AdamW(params, foreach=True, **kw)
    opt_step = torch.compile(opt.step) if mode else opt.step   # compiled optimizer (PyTorch tutorial)

    def fwd_bwd():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = fn(*xs)
            loss = M.loss_fn(workload, out, y)
        loss.backward()
        return out, loss

    def step():
        if mode == "max-autotune":
            torch.compiler.cudagraph_mark_step_begin()
        opt.zero_grad(set_to_none=True)
        out, loss = fwd_bwd()
        opt_step()
        return loss

    def probe():
        """grads and output at the initial params (before any update)."""
        opt.zero_grad(set_to_none=True)
        if mode == "max-autotune":
            torch.compiler.cudagraph_mark_step_begin()
        out, loss = fwd_bwd()
        sync()
        return {"out": to64(out), "loss": float(loss),
                "grads": {n: to64(p.grad) for n, p in m.named_parameters()}}

    if tool == "eager_graph":
        R.probe = probe()        # same kernels as the replay; params still initial
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=True)
        tc = time.perf_counter()
        with torch.cuda.graph(g):
            out = fn(*xs)
            sl = M.loss_fn(workload, out, y)
            sl.backward()
            opt.step()
        sync()
        R.info["capture_s"] = time.perf_counter() - tc
        R.call = g.replay
        R.first = None
    else:
        R.first_probe = probe
        R.first = None
        R.call = step
    R.info["build_s"] = time.perf_counter() - t0
    return R


def truestar_tool(workload, cfg, tool, m64, ins64, target):
    t0 = time.perf_counter()
    import truestar  # noqa: F401
    from truestar import ir
    from truestar.compiler import compile_program
    R = Run()
    R.info["import_truestar_s"] = time.perf_counter() - t0
    bf = M.is_bf16(cfg)
    dt = torch.bfloat16 if bf else torch.float32
    tsdt = "bfloat16" if bf else "float32"
    train = cfg.startswith("train")
    m32 = copy.deepcopy(m64).to(torch.float32).eval()
    ex = tuple(t.to(torch.float32) if t.is_floating_point() else t for t in ins64)
    xs = [dev(t, dt) for t in ins64]

    if tool == "truestar_kvq_int8":
        from truestar import kvquant as KQ
        q, k, v = xs
        kc = KQ.quantize(k, "int8", group=32)
        vc = KQ.quantize(v, "int8", group=32)
        R.call = lambda: KQ.decode_attention(q, kc, vc)
        R.first = R.call
        R.info["build_s"] = time.perf_counter() - t0
        R.info["note"] = "int8 K and V, one float32 scale per head and 32 tokens; quantization outside the timer"
        return R

    t1 = time.perf_counter()
    prog = ir.import_module(m32, ex, name=f"{workload}_{cfg}")
    R.info["ts_import_s"] = time.perf_counter() - t1
    if not train:
        t1 = time.perf_counter()
        cp = compile_program(prog, "cuda", tsdt)
        R.info["ts_compile_s"] = time.perf_counter() - t1
        upd = {4: 1, 5: 2} if workload == "decode" else None
        lst = list(xs)
        R.cp = cp
        if tool == "truestar_graph":
            gp = cp.graphed(update=upd)
            R.call = lambda: gp(lst)
        else:
            R.call = lambda: cp(lst, update=upd)
        R.first = R.call
        R.info["build_s"] = time.perf_counter() - t0
        return R

    from truestar import train as T
    from truestar.train.step import loss_and_grad
    loss = T.MSE() if workload == "tel" else T.CrossEntropy()
    if tool == "truestar_amp":
        # bf16 mixed precision step as shipped: build_train_step(amp=AutocastPolicy.cuda(bfloat16)),
        # CompiledTrainStep (compile_program mixed=True, float32 master weights), default verification
        from truestar.train.compiled import CompiledTrainStep
        t1 = time.perf_counter()
        optim = T.AdamW(M.LR, betas=M.BETAS, eps=M.EPS, weight_decay=M.WD)
        st = T.build_train_step(prog, loss, optim, params=m32, amp=T.AutocastPolicy.cuda(torch.bfloat16))
        R.info["ts_build_step_s"] = time.perf_counter() - t1
        t1 = time.perf_counter()
        cs = CompiledTrainStep(st, "cuda")
        R.info["ts_compile_s"] = time.perf_counter() - t1
        R.info["build_s"] = time.perf_counter() - t0
        R.info["amp"] = "truestar AutocastPolicy.cuda(bfloat16), mixed=True"
        R.cp = cs.cp
        x0 = xs[0]
        tgt = target.to("cuda") if workload != "tel" else dev(target, torch.float32)
        R.call = lambda: cs(x0, tgt, lr=M.LR)

        def first():
            outs = cs(x0, tgt, lr=M.LR)
            sync()
            R.probe = {"loss": float(outs[0]), "grads": {}}   # loss at the initial weights
            return None
        R.first = first
        return R
    t1 = time.perf_counter()
    optim = T.SGD(M.SGD_LR, momentum=M.SGD_MOM) if "sgd" in cfg else         T.AdamW(M.LR, betas=M.BETAS, eps=M.EPS, weight_decay=M.WD)
    st = T.build_train_step(prog, loss, optim, params=m32)
    R.info["ts_build_step_s"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    cp = compile_program(st.program, "cuda", "float32")
    R.info["ts_compile_s"] = time.perf_counter() - t1
    R.info["build_s"] = time.perf_counter() - t0
    R.cp = cp
    names = [v.name for v in st.program.inputs]
    tgt = target.to("cuda") if workload != "tel" else dev(target, torch.float32)
    lst = []
    for i, n in enumerate(names):
        if i == 0:
            lst.append(xs[0])
        elif i == 1:
            lst.append(tgt)
        elif n == "lr":
            lst.append(torch.tensor(M.SGD_LR if "sgd" in cfg else M.LR, dtype=torch.float32, device="cuda"))
        else:
            t = st.initial[n]
            lst.append(t.to("cuda", torch.float32) if t.is_floating_point() else t.cuda())
    first_carried = 3
    n_out = len(st.program.outputs)
    upd = {first_carried + k: 3 + k for k in range(n_out - 3)}
    R.info["train_step_inputs"] = len(names)
    if tool == "truestar_graph":
        gp = cp.graphed(update=upd)
        R.call = lambda: gp(lst)
    else:
        R.call = lambda: cp(lst, update=upd)
    R.first = None

    def probe():
        """forward, loss and gradients at the initial params: Truestar's loss_and_grad program,
        compiled the same way (its own float64 first call check included)."""
        pnames = st.param_names
        g, _, n_fwd = loss_and_grad(prog, loss, pnames)
        gcp = compile_program(g, "cuda", "float32")
        gin = []
        for v in g.inputs:
            if v.name in st.initial:
                gin.append(st.initial[v.name].to("cuda", torch.float32))
            elif len(gin) == 0:
                gin.append(xs[0])
            else:
                gin.append(tgt)
        outs = gcp(gin)
        sync()
        return {"loss": float(outs[n_fwd - 1]),
                "grads": {n: to64(outs[n_fwd + i]) for i, n in enumerate(pnames)}}
    R.late_probe = probe
    return R


# ----------------------------------------------------------------------------- main


def truestar_times(cp):
    try:
        return {"verify_s": cp.verify_seconds + cp.kernel_verify_seconds,
                "verify_region_s": cp.region_verify_seconds, "verify_end_to_end_s": cp.end_to_end_verify_seconds,
                "verify_kernel_s": cp.kernel_verify_seconds}
    except Exception as e:      # noqa: BLE001
        return {"verify_error": repr(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--tool", required=True)
    ap.add_argument("--phase", default="cold", choices=["cold", "warm"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=C.ROUNDS)
    ap.add_argument("--calls", type=int, default=C.CALLS)
    a = ap.parse_args()
    res = {"workload": a.workload, "cfg": a.cfg, "tool": a.tool, "phase": a.phase,
           "framework": "truestar" if a.tool.startswith("truestar") else "pytorch",
           "describe": M.CONFIGS[(a.workload, a.cfg)], "import_torch_s": IMPORT_TORCH_S,
           "versions": {"torch": torch.__version__, "cuda": torch.version.cuda,
                        "cudnn": torch.backends.cudnn.version()},
           "env": {k: os.environ.get(k) for k in ("TRUESTAR_VERIFY", "TRUESTAR_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
                                                  "TRITON_CACHE_DIR", "TRUESTAR_VERIFY_DEVICE")},
           "host": C.host_info()}
    try:
        import triton
        res["versions"]["triton"] = triton.__version__
    except Exception:   # noqa: BLE001
        pass
    res["gpu"] = torch.cuda.get_device_name()
    res["flags"] = pin(a.cfg)
    try:
        if a.tool.startswith("truestar"):
            import subprocess
            ts_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            try:
                res["versions"]["truestar_git"] = subprocess.run(["git", "-C", ts_dir, "rev-parse", "HEAD"],
                                                                 capture_output=True, text=True).stdout.strip()
            except Exception:   # noqa: BLE001
                pass
        m64, ins64, target = M.build(a.workload, a.cfg)
        ref = dict(np.load(os.path.join(a.data, f"{a.workload}__{a.cfg}.npz")))
        builder = truestar_tool if a.tool.startswith("truestar") else torch_tool
        if a.tool.startswith("truestar"):
            from truestar.kernel import tune as ktune
        sync()
        R = builder(a.workload, a.cfg, a.tool, m64, ins64, target)
        res.update(R.info)
        # ---- first call
        t1 = time.perf_counter()
        out = R.first() if R.first is not None else R.call()
        sync()
        res["first_call_s"] = time.perf_counter() - t1
        res["time_to_first_result_s"] = res["build_s"] + res["first_call_s"]
        res["process_to_first_result_s"] = time.perf_counter() - T_PROC
        if hasattr(R, "cp"):
            res.update(truestar_times(R.cp))
            res["tune_s"] = ktune.stats.seconds
            res["tune_searches"] = ktune.stats.searches
            res["tune_cache_hits"] = ktune.stats.cache_hits
            res["time_to_first_result_excl_verify_s"] = res["time_to_first_result_s"] - res.get("verify_s", 0.0)
            try:
                c = R.cp.report.counts()
                res["truestar_report"] = {k: c.get(k) for k in ("kernel", "library", "fallback", "host", "layout")}
            except Exception:   # noqa: BLE001
                pass
        # ---- correctness
        if a.cfg.startswith("train"):
            pr = getattr(R, "probe", None)
            if pr is not None:
                res["errors"] = train_errors(pr, ref)
        elif out is not None:
            res["errors"] = {"out": C.errors(to64(out), ref["ref_out"])}
        if a.phase == "warm":
            C.write_json(a.out, res)
            return
        # ---- warm up and timing
        for _ in range(C.WARMUP):
            R.call()
        sync()
        res["timing"] = C.measure(R.call, sync, flush, [os.getpid()], a.rounds, a.calls, event_timer=event_timer)
        res["peak_mem_mib"] = torch.cuda.max_memory_allocated() / 2 ** 20
        if a.cfg.startswith("train") and "errors" not in res:
            if hasattr(R, "first_probe"):
                # params moved during timing: rebuild a fresh tool for the probe (same process, same caches)
                m64b, ins64b, targetb = M.build(a.workload, a.cfg)
                R2 = torch_tool(a.workload, a.cfg, a.tool, m64b, ins64b, targetb)
                res["errors"] = train_errors(R2.first_probe(), ref)
            elif hasattr(R, "late_probe"):
                res["errors"] = train_errors(R.late_probe(), ref)
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()[-6000:]
    C.write_json(a.out, res)


def train_errors(pr, ref):
    errs = {"loss_abs": abs(pr["loss"] - float(ref["ref_loss"])),
            "loss_rel": abs(pr["loss"] - float(ref["ref_loss"])) / abs(float(ref["ref_loss"]))}
    worst, worst_name, l2 = 0.0, None, []
    for n, gv in pr["grads"].items():
        key = "ref_grad__" + n
        if key not in ref:
            continue
        e = C.errors(gv, ref[key])
        l2.append(e.get("rel_l2", float("nan")))
        if e.get("max_rel_to_max", 0) > worst:
            worst, worst_name = e["max_rel_to_max"], n
    errs["grad_worst_max_rel_to_max"] = worst if l2 else None
    errs["grad_worst_param"] = worst_name
    errs["grad_median_rel_l2"] = float(np.median(l2)) if l2 else None
    errs["grads_compared"] = len(l2)
    if "out" in pr:
        errs["out"] = C.errors(pr["out"], ref["ref_out"])
    return errs


if __name__ == "__main__":
    main()
