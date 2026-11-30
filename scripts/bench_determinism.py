"""What determinism costs: Truestar against PyTorch, torch.compile, vLLM and SGLang in their deterministic modes.

Truestar's claim: its default is bitwise run to run, and with ``deterministic=True`` a row's bits do not
depend on the batch it is in. Other stacks reach that with flags that cost speed. This script measures
both sides on one GPU and checks every mode's claim instead of trusting it (docs/DETERMINISM_COST.md).

    PYTHONPATH=src python scripts/bench_determinism.py ops    [--rows mlp,tel,...] [--rounds 21] [--json out.json]
    PYTHONPATH=src python scripts/bench_determinism.py ops    --digest-only --json out.json   (verification only)
    PYTHONPATH=src python scripts/bench_determinism.py decode [--methods ...] [--batches 1,8,32] [--json out.json]
    python scripts/bench_determinism.py remote-engines [--engines vllm,sglang] [--out DIR]   (Modal L4)

``ops``: the fair bench rows (scripts/fairbench/fb_models.py: MLP, TransformerEncoderLayer, resnet18,
causal attention, matmul 4096^3) in float32 (TF32 off) and bfloat16, plus a float32 SGD momentum train
step (MLP, resnet18), in one process. Tools:

    torch eager                 cudnn.benchmark, no determinism flags (the fast mode, for the cost)
    torch eager det             use_deterministic_algorithms(True), cudnn.deterministic, CUBLAS_WORKSPACE_CONFIG
    compile max-autotune        torch.compile(mode="max-autotune", dynamic=False)
    compile max-autotune det    the same, compiled and run under the determinism flags (Inductor's
                                deterministic mode follows them: no template or reduction autotuning)
    truestar default            compile_program(...) as shipped (deterministic=None, torch flags off)
    truestar det                compile_program(..., deterministic=True)

CUBLAS_WORKSPACE_CONFIG=:4096:8 is set for the whole process (it must be set before cuBLAS starts),
so every tool runs with it. Per row and tool:

* float64: the output against a float64 CPU run of the same module on the same (rounded) weights and
  inputs (max abs error over max |ref|); train rows: the loss and the parameters after one step from
  the initial weights against the float64 step (error over the size of the float64 update).
* run to run: the same call 3 times at the full batch, bitwise. Train rows: 3 times (restore the state
  after the first step, run 2 steps), every parameter and momentum buffer bitwise.
* batch invariance (inference rows): the first rows computed at batch 1 and 3 against the same rows of
  the full batch, bitwise (and the largest difference). Each batch size is its own compiled object.
* time: tools interleaved in a shuffled order every round, about 0.5 s of warm up right before each
  timed sample, a sample is G calls and one sync (G sized to about 20 ms), median and p10/p90 of
  ``--rounds`` samples; FLOPs from torch's FlopCounterMode on the eager module, as achieved TFLOPS
  against the L4 peak (a roofline sanity check: above 100% means the timing is wrong).

``decode``: greedy decoding on the ``bench`` preset of truestar serve (Llama style: vocab 8192, width
512, 4 layers, 8 query and 2 KV heads, SwiGLU 1408, random weights), B requests of 32 prompt tokens and
64 new tokens each, batches 1, 8, 32. Methods: ``truestar`` (truestar serve, compiled cuda,
deterministic), ``eager`` / ``eager-det`` (a static batch PyTorch loop over a dense cache, float32 and
bfloat16, without and with the determinism flags), ``vllm`` / ``vllm-bi`` (VLLM_BATCH_INVARIANT=1),
``sglang`` / ``sglang-det`` (enable_deterministic_inference, triton and flashinfer attention). Engines
and their flags each run in their own process (the flags are read at import). Checked: request 0 to 7
alone against the same requests inside batch 8 and 32 (tokens and logprobs bitwise), 3 repeats of
batch 8, and every greedy token against a teacher forced float64 forward (tokens, logprob error).
Timed: the whole generate call for B requests, median and p10/p90 of ``--reps`` runs.

``remote-engines``: builds the vLLM and SGLang images of scripts/modal_serving.py (the same pins, so
Modal reuses them), uploads src/ and scripts/, and runs ``decode`` for each engine mode in its own
process inside one L4 container per engine, with truestar and eager decode in the same container (the
same GPU) when they import there.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # before anything starts cuBLAS

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# NVIDIA L4 datasheet: 30.3 TFLOPS float32 (no tensor cores), 121 TFLOPS dense bfloat16 tensor, 300 GB/s
PEAK_TFLOPS = {"float32": 30.3, "bfloat16": 121.0}
PEAK_GBS = 300.0

INFER_ROWS = [("mlp", "infer_fp32"), ("mlp", "infer_bf16"), ("tel", "infer_fp32"), ("tel", "infer_bf16"),
              ("resnet18", "infer_fp32"), ("resnet18", "infer_bf16"), ("attn", "fp32_causal"),
              ("attn", "bf16_causal"), ("matmul", "fp32_4096"), ("matmul", "bf16_4096")]
TRAIN_ROWS = [("mlp", "train_sgd_fp32"), ("resnet18", "train_sgd_fp32")]
TOOLS = ["torch eager", "torch eager det", "compile max-autotune", "compile max-autotune det",
         "truestar default", "truestar det"]


# ----------------------------------------------------------------------------- shared helpers


def pct(xs, q):
    s = sorted(xs)
    if not s:
        return None
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summary(xs):
    return {"median": statistics.median(xs), "p10": pct(xs, 0.1), "p90": pct(xs, 0.9), "min": min(xs),
            "n": len(xs)}


def digest(t) -> str:
    import torch
    t = t.detach().contiguous()
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)
    return hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()[:16]


def bitwise(a, b) -> bool:
    """Same shape, dtype and bits (NaN payloads included)."""
    import torch
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.is_floating_point():
        iv = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
        return torch.equal(a.contiguous().view(iv), b.contiguous().view(iv))
    return torch.equal(a, b)


def maxdiff(a, b) -> float:
    d = (a.double() - b.double()).abs()
    d = d[~torch_isnan(d)]
    return float(d.max()) if d.numel() else 0.0


def torch_isnan(t):
    return t != t


def errors(out, ref):
    """float64 numpy-free error of a tensor against a float64 tensor (CPU)."""
    o = out.detach().double().cpu()
    r = ref.detach().double().cpu()
    if o.shape != r.shape:
        return {"shape_mismatch": [list(o.shape), list(r.shape)]}
    d = (o - r).abs()
    finite = bool(torch_isfinite(o))
    mref = float(r.abs().max()) or 1e-300
    return {"max_rel_to_max": float(d.max()) / mref, "rel_l2": float((o - r).norm() / max(float(r.norm()), 1e-300)),
            "finite": finite}


def torch_isfinite(t):
    import torch
    return torch.isfinite(t).all()


# ----------------------------------------------------------------------------- ops: modes and tools


def set_mode(det: bool):
    import torch
    torch.use_deterministic_algorithms(det)
    torch.backends.cudnn.deterministic = det
    torch.backends.cudnn.benchmark = not det


def pin_precision():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def sync():
    import torch
    torch.cuda.synchronize()


def batched_inputs(workload):
    """Indices of the inputs that carry the batch (dim 0)."""
    return [0] if workload == "matmul" else None     # None: every input


def slice_inputs(workload, ins, b):
    idx = batched_inputs(workload)
    return tuple(t[:b] if (idx is None or i in idx) else t for i, t in enumerate(ins))


class Tool:
    def __init__(self, name):
        self.name = name
        self.det = name.endswith(" det")
        self.compile = name.startswith("compile")
        self.truestar = name.startswith("truestar")

    def mode(self):
        # Truestar runs with the torch flags off in both of its modes: its determinism is its own
        set_mode(self.det and not self.truestar)


def build_infer(tool: Tool, workload, cfg, m64, ins64, b, progs):
    """A callable returning the output tensor at batch b. The output may be a static buffer that the
    next call overwrites; callers clone it."""
    import torch
    import fb_models as M
    bf = M.is_bf16(cfg)
    dt = torch.bfloat16 if bf else torch.float32
    ins = slice_inputs(workload, ins64, b)
    xs = [t.to("cuda", dt) if t.is_floating_point() else t.to("cuda") for t in ins]
    tool.mode()
    if tool.truestar:
        from truestar import ir
        from truestar.compiler import compile_program
        key = (workload, cfg, b)
        if key not in progs:
            m32 = copy.deepcopy(m64).to(torch.float32).eval()
            ex = tuple(t.to(torch.float32) if t.is_floating_point() else t for t in ins)
            progs[key] = ir.import_module(m32, ex, name=f"det_{workload}_{cfg}_b{b}")
        cp = compile_program(progs[key], "cuda", "bfloat16" if bf else "float32",
                             deterministic=True if tool.det else None)
        lst = list(xs)
        return (lambda: cp(lst)[0]), cp
    m = copy.deepcopy(m64).to("cuda", dt).eval()
    if workload == "resnet18":
        m = m.to(memory_format=torch.channels_last)
        xs = [xs[0].contiguous(memory_format=torch.channels_last)]
    if tool.compile:
        fn = torch.compile(m, mode="max-autotune", dynamic=False)

        def call():
            torch.compiler.cudagraph_mark_step_begin()
            with torch.no_grad():
                return fn(*xs)
        return call, None

    def call():
        with torch.no_grad():
            return m(*xs)
    return call, None


class TrainRun:
    """One tool's train step: ``step()`` returns the loss tensor; ``carried()`` the tensors a step
    updates (params, then optimizer state) and ``params()`` the params by torch name."""


def build_train(tool: Tool, workload, cfg, m64, ins64, target, accept_ill=False):
    import torch
    import fb_models as M
    R = TrainRun()
    tool.mode()
    x = ins64[0].to("cuda", torch.float32)
    y = target.to("cuda") if not target.is_floating_point() else target.to("cuda", torch.float32)
    if tool.truestar:
        from truestar import ir
        from truestar import train as T
        from truestar.compiler import compile_program
        m32 = copy.deepcopy(m64).to(torch.float32).eval()
        prog = ir.import_module(m32, (ins64[0].to(torch.float32),), name=f"det_{workload}_{cfg}")
        loss = T.MSE() if workload == "tel" else T.CrossEntropy()
        st = T.build_train_step(prog, loss, T.SGD(M.SGD_LR, momentum=M.SGD_MOM), params=m32)
        kw = {"accept_ill_conditioned": True} if accept_ill else {}
        cp = compile_program(st.program, "cuda", "float32", deterministic=True if tool.det else None, **kw)
        names = [v.name for v in st.program.inputs]
        lst = []
        for i, n in enumerate(names):
            if i == 0:
                lst.append(x)
            elif i == 1:
                lst.append(y)
            elif n == "lr":
                lst.append(torch.tensor(M.SGD_LR, dtype=torch.float32, device="cuda"))
            else:
                t = st.initial[n]
                lst.append(t.to("cuda", torch.float32) if t.is_floating_point() else t.cuda())
        n_out = len(st.program.outputs)
        upd = {3 + k: 3 + k for k in range(n_out - 3)}
        R.cp = cp
        R.step = lambda: cp(lst, update=upd)[0]
        R.carried = lambda: lst[3:]
        pos = {n: i for i, n in enumerate(names)}
        R.params = lambda: {n: lst[pos[n]] for n in st.param_names}
        R.grads = lambda: {n: lst[pos[n + ".momentum_buffer"]] for n in st.param_names
                           if n + ".momentum_buffer" in pos}
        return R
    m = copy.deepcopy(m64).to("cuda", torch.float32).eval()
    params = list(m.parameters())
    opt = torch.optim.SGD(params, lr=M.SGD_LR, momentum=M.SGD_MOM,
                          **({"foreach": True} if tool.compile else {"fused": True}))
    fn = torch.compile(m, mode="max-autotune", dynamic=False) if tool.compile else m
    ostep = torch.compile(opt.step) if tool.compile else opt.step

    def step():
        if tool.compile:
            torch.compiler.cudagraph_mark_step_begin()
        opt.zero_grad(set_to_none=True)
        out = fn(x)
        lo = M.loss_fn(workload, out, y)
        lo.backward()
        ostep()
        return lo
    R.cp = None
    R.step = step
    R.carried = lambda: params + [opt.state[p]["momentum_buffer"] for p in params if "momentum_buffer" in opt.state[p]]
    R.params = lambda: dict(m.named_parameters())
    R.grads = lambda: {n: opt.state[p]["momentum_buffer"] for n, p in m.named_parameters()}
    return R


def flops_of(call):
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc:
            call()
        return int(fc.get_total_flops())
    except Exception:  # noqa: BLE001
        return None


def time_tools(calls, rounds, warm_s=0.5, target_s=0.02, log=print):
    """calls: {name: (callable, tool)}. Interleaved, shuffled per round, warm up right before each
    sample. Returns {name: summary of seconds per call}."""
    gsize = {}
    for n, (c, tool) in calls.items():           # size G from a first measurement
        tool.mode()
        c()
        sync()
        t = time.perf_counter()
        k = 0
        while time.perf_counter() - t < 0.2:
            c()
            k += 1
            if k % 4 == 0:
                sync()
        sync()
        per = (time.perf_counter() - t) / max(k, 1)
        gsize[n] = max(1, min(400, int(round(target_s / max(per, 1e-7)))))
    samples = {n: [] for n in calls}
    order = list(calls)
    rng = random.Random(1127)
    for _ in range(rounds):
        rng.shuffle(order)
        for n in order:
            c, tool = calls[n]
            tool.mode()
            g = gsize[n]
            t = time.perf_counter()
            while time.perf_counter() - t < warm_s:
                for _ in range(g):
                    c()
                sync()
            t = time.perf_counter()
            for _ in range(g):
                c()
            sync()
            samples[n].append((time.perf_counter() - t) / g)
    return {n: dict(summary(v), calls_per_sample=gsize[n]) for n, v in samples.items()}


def run_infer_row(workload, cfg, tools, rounds, digest_only, log):
    import torch
    import fb_models as M
    bcfg = cfg.replace("fp32_causal", "bf16_causal")       # the fair bench defines the causal row in bf16
    m64, ins64, _ = M.build(workload, bcfg)
    if cfg == "fp32_causal":                               # same shapes, float32 inputs from the same seed
        m64, ins64, _ = M.build(workload, "bf16_causal")
        g = torch.Generator().manual_seed(1234)
        ins64 = tuple(torch.randn(4, 16, 2048, 64, generator=g).double() for _ in range(3))
    ref = M.reference(workload, bcfg if cfg != "fp32_causal" else "x", m64, ins64, None)["ref_out"]
    ref = torch.from_numpy(ref)
    B = ins64[0].shape[0]
    sizes = sorted({1, min(3, B), B})
    row = {"workload": workload, "cfg": cfg, "describe": M.CONFIGS.get((workload, bcfg)), "batch": B,
           "sizes": sizes, "tools": {}}
    if cfg == "fp32_causal":
        row["describe"] = "causal attention forward, B4 H16 S2048 D64, float32 (TF32 off)"
    progs = {}
    timed = {}
    for name in tools:
        tool = Tool(name)
        rec = {"verified_first_call": None}
        outs = {}
        try:
            for b in sizes:
                t0 = time.perf_counter()
                fn, cp = build_infer(tool, workload, cfg, m64, ins64, b, progs)
                tool.mode()
                outs[b] = fn().clone()
                sync()
                rec[f"build_and_first_call_s_b{b}"] = round(time.perf_counter() - t0, 2)
                if b == B:
                    rep = [fn().clone() for _ in range(2)]
                    sync()
                    rec["run_to_run_bitwise"] = all(bitwise(outs[B], r) for r in rep)
                    rec["run_to_run_max_diff"] = max(maxdiff(outs[B], r) for r in rep)
                    rec["digest"] = digest(outs[B])
                    rec["float64"] = errors(outs[B], ref)
                    if cp is not None:
                        try:
                            c = cp.report.counts()
                            rec["truestar_report"] = {k: c.get(k) for k in ("kernel", "library", "fallback", "host")}
                        except Exception:  # noqa: BLE001
                            pass
                    timed[name] = (fn, tool)
                else:
                    del fn
            inv = {}
            for b in sizes[:-1]:
                a, full = outs[b], outs[B][:b]
                inv[str(b)] = {"bitwise": bitwise(a, full), "max_diff": maxdiff(a, full)}
            rec["batch_invariance"] = inv
            rec["batch_invariant"] = all(v["bitwise"] for v in inv.values())
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {str(e)[:600]}"
            rec["traceback"] = traceback.format_exc()[-2500:]
        row["tools"][name] = rec
        log(f"  {workload} {cfg} {name}: " + json.dumps({k: rec.get(k) for k in
            ("run_to_run_bitwise", "batch_invariant", "digest", "error")}, default=str), flush=True)
        outs.clear()
    if "torch eager" in timed:
        row["flops"] = flops_of(timed["torch eager"][0])
    if not digest_only and timed:
        t = time_tools(timed, rounds)
        for n, s in t.items():
            row["tools"][n]["time_s"] = s
            if row.get("flops"):
                dtn = "bfloat16" if "bf16" in cfg else "float32"
                tf = row["flops"] / s["median"] / 1e12
                row["tools"][n]["tflops"] = tf
                row["tools"][n]["pct_peak"] = 100 * tf / PEAK_TFLOPS[dtn]
    timed.clear()
    progs.clear()
    reset_torch()
    return row


def reset_torch():
    import gc
    import torch
    try:
        torch._dynamo.reset()
    except Exception:  # noqa: BLE001
        pass
    gc.collect()
    torch.cuda.empty_cache()


def run_train_row(workload, cfg, tools, rounds, digest_only, log):
    import torch
    import fb_models as M
    m64, ins64, target = M.build(workload, cfg)
    # float64 reference of the first step: SGD with momentum starts its buffer at the gradient, so
    # p1 = p0 - lr * g and the update is lr * g
    m64.zero_grad(set_to_none=True)
    out = m64(*ins64)
    lo = M.loss_fn(workload, out, target)
    lo.backward()
    ref_loss = float(lo)
    ref_g = {n: p.grad.detach().clone() for n, p in m64.named_parameters()}
    m64.zero_grad(set_to_none=True)
    row = {"workload": workload, "cfg": cfg, "describe": M.CONFIGS.get((workload, cfg)),
           "batch": ins64[0].shape[0], "tools": {}}
    timed = {}
    for name in tools:
        tool = Tool(name)
        rec = {}
        try:
            t0 = time.perf_counter()
            accept = False
            try:
                R = build_train(tool, workload, cfg, m64, ins64, target)
                tool.mode()
                loss1 = R.step().detach().clone()
                sync()
            except Exception as e:  # noqa: BLE001
                if not tool.truestar:
                    raise
                rec["refused_as_shipped"] = f"{type(e).__name__}: {str(e)[:600]}"
                accept = True
                R = build_train(tool, workload, cfg, m64, ins64, target, accept_ill=True)
                tool.mode()
                loss1 = R.step().detach().clone()
                sync()
                rec["accept_ill_conditioned"] = True
            rec["build_and_first_step_s"] = round(time.perf_counter() - t0, 2)
            # after the first step the momentum buffer is the gradient (buf = g, no dampening)
            gs = R.grads()
            worst, wname, l2 = 0.0, None, []
            for n, gv in gs.items():
                if n not in ref_g or tuple(gv.shape) != tuple(ref_g[n].shape):
                    continue
                e = errors(gv, ref_g[n])
                l2.append(e["rel_l2"])
                if e["max_rel_to_max"] > worst:
                    worst, wname = e["max_rel_to_max"], n
            rec["float64"] = {"loss_rel": abs(float(loss1) - ref_loss) / abs(ref_loss),
                              "grad_worst_max_rel_to_max": worst, "worst_param": wname,
                              "grad_median_rel_l2": statistics.median(l2) if l2 else None,
                              "grads_compared": len(l2), "of": len(ref_g)}
            R.step()
            sync()
            snap = [t.detach().clone() for t in R.carried()]
            hashes = []
            for _ in range(3):
                with torch.no_grad():
                    for t, s in zip(R.carried(), snap):
                        t.copy_(s)
                tool.mode()
                R.step()
                R.step()
                sync()
                hashes.append(hashlib.sha256(b"".join(digest(t).encode() for t in R.carried())).hexdigest()[:16])
            rec["run_to_run_bitwise"] = len(set(hashes)) == 1
            rec["digests"] = hashes
            rec["digest"] = hashes[0]
            timed[name] = (R.step, tool)
            if R.cp is not None and accept:
                rec["note"] = "Truestar refused this step at its first call check; rerun with accept_ill_conditioned=True"
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {str(e)[:600]}"
            rec["traceback"] = traceback.format_exc()[-2500:]
        row["tools"][name] = rec
        log(f"  {workload} {cfg} {name}: " + json.dumps({k: rec.get(k) for k in
            ("run_to_run_bitwise", "float64", "refused_as_shipped", "error")}, default=str)[:900], flush=True)
    if "torch eager" in timed:
        row["flops"] = flops_of(timed["torch eager"][0])
    if not digest_only and timed:
        t = time_tools(timed, rounds)
        for n, s in t.items():
            row["tools"][n]["time_s"] = s
            if row.get("flops"):
                tf = row["flops"] / s["median"] / 1e12
                row["tools"][n]["tflops"] = tf
                row["tools"][n]["pct_peak"] = 100 * tf / PEAK_TFLOPS["float32"]
    timed.clear()
    reset_torch()
    return row


def cmd_ops(a):
    import torch
    sys.path.insert(0, os.path.join(HERE, "fairbench"))
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 512
    try:
        torch._dynamo.config.accumulated_cache_size_limit = 4096
    except Exception:  # noqa: BLE001
        pass
    pin_precision()
    rows = [r for r in INFER_ROWS + TRAIN_ROWS if not a.rows or r[0] in a.rows.split(",") or
            f"{r[0]}:{r[1]}" in a.rows.split(",")]
    tools = a.tools.split(",") if a.tools else TOOLS
    out = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version(), "rounds": a.rounds, "digest_only": a.digest_only,
           "env": {"CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                   "TRUESTAR_VERIFY": os.environ.get("TRUESTAR_VERIFY")},
           "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
           "inductor_has_batch_invariant": _inductor_has("batch_invariant"),
           "rows": []}
    try:
        import triton
        out["triton"] = triton.__version__
    except Exception:  # noqa: BLE001
        pass
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)
    t0 = time.time()
    for w, c in rows:
        print(f"[{time.time() - t0:7.1f}s] {w} {c}", flush=True)
        try:
            fn = run_train_row if c.startswith("train") else run_infer_row
            out["rows"].append(fn(w, c, tools, a.rounds, a.digest_only, print))
        except Exception as e:  # noqa: BLE001
            out["rows"].append({"workload": w, "cfg": c, "error": f"{type(e).__name__}: {e}",
                                "traceback": traceback.format_exc()[-2500:]})
            print("  row failed:", e, flush=True)
        # one line per finished row, so a caller that streams stdout keeps every finished row even
        # when the process or its container is stopped before the end
        print("ROW_JSON " + json.dumps(out["rows"][-1], default=str), flush=True)
        if a.json:
            with open(a.json, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=1, default=str)
    out["seconds"] = time.time() - t0
    emit(out, a.json)
    print(table_ops(out))


def _inductor_has(name):
    try:
        import torch._inductor.config as ic
        return hasattr(ic, name)
    except Exception:  # noqa: BLE001
        return False


def emit(out, path):
    text = json.dumps(out, indent=1, default=str)
    if path:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    print("JSON_BEGIN")
    print(json.dumps(out, default=str))
    print("JSON_END", flush=True)


def _ms(rec):
    t = rec.get("time_s")
    if not t:
        return "-"
    return f"{t['median'] * 1e3:.3f} ({t['p10'] * 1e3:.3f} to {t['p90'] * 1e3:.3f})"


def _bits(rec, train=False):
    if "error" in rec:
        return "error"
    r = "yes" if rec.get("run_to_run_bitwise") else "NO"
    if train:
        return r
    b = rec.get("batch_invariant")
    return f"{r} / {'yes' if b else 'NO'}"


def table_ops(out):
    lines = ["| workload | tool | ms median (p10 to p90) | % peak | run to run / batch invariant | float64 error |",
             "|---|---|---|---|---|---|"]
    for row in out["rows"]:
        if "tools" not in row:
            lines.append(f"| {row['workload']} {row['cfg']} | - | {row.get('error')} | | | |")
            continue
        train = row["cfg"].startswith("train")
        for n, rec in row["tools"].items():
            f = rec.get("float64") or {}
            err = f.get("max_rel_to_max", f.get("grad_worst_max_rel_to_max"))
            pk = rec.get("pct_peak")
            lines.append(f"| {row['workload']} {row['cfg']} | {n}{' (accept_ill_conditioned)' if rec.get('accept_ill_conditioned') else ''} "
                         f"| {_ms(rec) if 'error' not in rec else rec['error'][:80]} | "
                         f"{'' if pk is None else f'{pk:.0f}%'} | {_bits(rec, train)} | "
                         f"{'' if err is None else f'{err:.2e}'} |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- decode


def bench_model(dtype="float32"):
    """truestar serve's bench preset (float64 TinyLM) and its weights rounded to dtype."""
    import torch
    from truestar.serve.model import TinyLM, config, make_weights
    c = config("bench")
    w = make_weights(c)
    if dtype != "float32":
        dt = {"bfloat16": torch.bfloat16}[dtype]
        w = {k: torch.tensor(v).to(dt).double().numpy() for k, v in w.items()}
    return TinyLM(c, w), c, w


def hf_dir(path, dtype):
    """The bench preset as a Hugging Face LlamaForCausalLM directory in dtype (what vLLM and SGLang load)."""
    import torch
    from safetensors.torch import save_file
    _, c, w = bench_model(dtype)
    dt = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
    names = {"n1": "input_layernorm", "n2": "post_attention_layernorm", "q": "self_attn.q_proj",
             "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj", "gate": "mlp.gate_proj",
             "up": "mlp.up_proj", "down": "mlp.down_proj"}
    sd = {"model.embed_tokens.weight": w["embed"], "model.norm.weight": w["norm"], "lm_head.weight": w["head"]}
    for l in range(c.layers):
        for k, v in names.items():
            sd[f"model.layers.{l}.{v}.weight"] = w[f"l{l}.{k}"]
    os.makedirs(path, exist_ok=True)
    save_file({k: torch.tensor(v).to(dt).contiguous() for k, v in sd.items()}, os.path.join(path, "model.safetensors"),
              metadata={"format": "pt"})
    conf = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "vocab_size": c.vocab,
            "hidden_size": c.dim, "intermediate_size": c.ffn, "num_hidden_layers": c.layers,
            "num_attention_heads": c.heads, "num_key_value_heads": c.kv_heads, "head_dim": c.head_dim,
            "max_position_embeddings": 512, "rms_norm_eps": c.eps, "rope_theta": c.theta, "rope_scaling": None,
            "tie_word_embeddings": False, "hidden_act": "silu", "attention_bias": False, "mlp_bias": False,
            "torch_dtype": dtype, "dtype": dtype, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0}
    with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as f:
        json.dump(conf, f, indent=1)
    with open(os.path.join(path, "generation_config.json"), "w", encoding="utf-8") as f:
        json.dump({"bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0}, f)
    return path


def decode_prompts(n, plen):
    import numpy as np
    g = np.random.Generator(np.random.PCG64(5))
    return [[int(x) for x in g.integers(3, 256, plen)] for _ in range(n)]


class TruestarDecode:
    def __init__(self, new):
        from truestar.serve.engine import Engine, StepRunner
        self.m, self.c, _ = bench_model("float32")
        self.runner = StepRunner(self.m, "cuda")
        Engine(self.m, runner=self.runner, max_rows=512).warmup()
        self.new = new
        self.dtype = "float32"
        self.info = {"fallbacks": getattr(self.runner, "fallbacks", None), "deterministic": True}

    def run(self, prompts):
        from truestar.serve.engine import Engine, Request
        eng = Engine(self.m, runner=self.runner, max_batch=len(prompts), prefix_cache=False, max_rows=512)
        seqs = [eng.submit(Request(p, max_tokens=self.new)) for p in prompts]
        eng.run_until_idle()
        return [list(s.out) for s in seqs], [list(s.logprobs) for s in seqs]


class EagerDecode:
    def __init__(self, new, dtype, det):
        import torch
        m, self.c, _ = bench_model(dtype)
        dt = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
        self.m = m.to(dt).cuda()
        # rotary tables in float32, then cast to the model dtype (what serving engines do)
        self.m.inv_freq = self.m.inv_freq.float()
        orig = self.m._rope
        self.m._rope = lambda pos, _o=orig, _d=dt: tuple(t.to(_d) for t in _o(pos))
        self.new, self.dtype, self.det = new, dtype, det
        self.info = {"flags": "use_deterministic_algorithms + cudnn.deterministic" if det else "none"}

    def run(self, prompts):
        import torch
        set_mode(self.det)
        c = self.m.c
        p = torch.tensor(prompts, device="cuda")
        b, t0 = p.shape
        dt = self.m.embed.dtype
        kc = torch.zeros(c.layers, b, c.kv_heads, t0 + self.new, c.head_dim, device="cuda", dtype=dt)
        vc = torch.zeros_like(kc)
        toks, lps = [], []
        with torch.no_grad():
            lg = self.m.dense_step(p, 0, kc, vc)[:, -1]
            for i in range(self.new):
                lp = torch.log_softmax(lg.float(), -1)
                nxt = lg.argmax(-1)
                toks.append(nxt)
                lps.append(lp.gather(1, nxt[:, None])[:, 0])
                if i + 1 < self.new:
                    lg = self.m.dense_step(nxt[:, None], t0 + i, kc, vc)[:, -1]
        set_mode(False)
        return torch.stack(toks, 1).tolist(), torch.stack(lps, 1).double().tolist()


class VllmDecode:
    def __init__(self, new, dtype, bi, workdir):
        import vllm
        from vllm import LLM
        d = hf_dir(os.path.join(workdir, f"bench_{dtype}"), dtype)
        self.llm = LLM(model=d, tokenizer=d, skip_tokenizer_init=True, dtype=dtype, seed=0, max_model_len=256,
                       gpu_memory_utilization=0.45, max_num_seqs=32, enable_prefix_caching=False)
        self.new, self.dtype = new, dtype
        self.info = {"version": vllm.__version__, "VLLM_BATCH_INVARIANT": os.environ.get("VLLM_BATCH_INVARIANT"),
                     "prefix_caching": False}

    def run(self, prompts):
        from vllm import SamplingParams
        sp = SamplingParams(temperature=0.0, max_tokens=self.new, ignore_eos=True, logprobs=1, detokenize=False)
        outs = self.llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False)
        toks, lps = [], []
        for o in outs:
            c = o.outputs[0]
            t = [int(x) for x in c.token_ids]
            toks.append(t)
            lps.append([float(getattr(d[k], "logprob", d[k])) for k, d in zip(t, c.logprobs)])
        return toks, lps


class SglangDecode:
    def __init__(self, new, dtype, det, backend, workdir):
        import sglang
        d = hf_dir(os.path.join(workdir, f"bench_{dtype}"), dtype)
        kw = dict(model_path=d, skip_tokenizer_init=True, dtype=dtype, random_seed=0, mem_fraction_static=0.45,
                  context_length=256, max_running_requests=32, disable_radix_cache=True, log_level="error")
        if backend:
            kw["attention_backend"] = backend
        if det:
            kw["enable_deterministic_inference"] = True
        self.engine = sglang.Engine(**kw)
        self.new, self.dtype = new, dtype
        self.info = {"version": sglang.__version__, "deterministic": det, "attention_backend": backend,
                     "radix_cache": False}

    def run(self, prompts):
        outs = self.engine.generate(input_ids=[list(p) for p in prompts],
                                    sampling_params={"temperature": 0.0, "max_new_tokens": self.new, "ignore_eos": True},
                                    return_logprob=True)
        if isinstance(outs, dict):
            outs = [outs]
        toks, lps = [], []
        for o in outs:
            toks.append([int(t) for t in o["output_ids"]])
            lps.append([float(x[0]) for x in o["meta_info"]["output_token_logprobs"]])
        return toks, lps

    def close(self):
        self.engine.shutdown()


def float64_check(prompts, toks, lps, dtype):
    """Each request's greedy tokens against a teacher forced float64 forward of the same weights
    (rounded to dtype): first token that differs, its relative gap (a near tie when tiny), and the
    largest logprob error before it."""
    import torch
    m, _, _ = bench_model(dtype)
    res = []
    with torch.no_grad():
        for p, t, lp in zip(prompts, toks, lps):
            ids = torch.tensor([p + t[:-1]])
            full = m.full_logits(ids)[0, len(p) - 1:]
            ref_tok = full.argmax(-1).tolist()
            ref_lp = torch.log_softmax(full, -1)
            first = next((i for i, (a, b) in enumerate(zip(t, ref_tok)) if a != b), None)
            n = first if first is not None else len(t)
            r = {"tokens_equal": first is None, "first_difference": first,
                 "logprob_max_error": max((abs(ref_lp[i, k].item() - lp[i]) for i, k in enumerate(t[:n])), default=0.0)}
            if first is not None:
                row = full[first]
                r["tie_gap"] = abs(row[t[first]].item() - row[ref_tok[first]].item()) / row.abs().max().item()
            res.append(r)
    return {"requests": len(res), "tokens_equal": sum(r["tokens_equal"] for r in res),
            "logprob_max_error": max(r["logprob_max_error"] for r in res),
            "differences": [r for r in res if not r["tokens_equal"]]}


def make_method(name, new, workdir):
    if name == "truestar":
        return TruestarDecode(new)
    if name.startswith("eager"):
        parts = name.split(":")           # eager[-det]:dtype
        return EagerDecode(new, parts[1] if len(parts) > 1 else "float32", parts[0].endswith("-det"))
    if name.startswith("vllm"):
        parts = name.split(":")
        return VllmDecode(new, parts[1] if len(parts) > 1 else "bfloat16", parts[0] == "vllm-bi", workdir)
    if name.startswith("sglang"):
        parts = name.split(":")           # sglang[-det]:dtype[:backend]
        return SglangDecode(new, parts[1] if len(parts) > 1 else "bfloat16", parts[0] == "sglang-det",
                            parts[2] if len(parts) > 2 else None, workdir)
    raise ValueError(name)


def decode_one(name, batches, plen, new, reps, workdir, log=print):
    """One method: build, check, time. Returns its record."""
    import torch
    rec = {"method": name}
    t0 = time.perf_counter()
    try:
        meth = make_method(name, new, workdir)
        rec["build_s"] = round(time.perf_counter() - t0, 1)
        rec["dtype"] = meth.dtype
        rec["info"] = meth.info
        P = decode_prompts(max(batches), plen)
        k = min(8, max(batches))
        alone = [meth.run([P[i]]) for i in range(k)]
        alone_t = [a[0][0] for a in alone]
        alone_l = [a[1][0] for a in alone]
        inv = {}
        for b in batches:
            if b == 1:
                continue
            toks, lps = meth.run(P[:b])
            n = min(k, b)
            inv[str(b)] = {"tokens_equal": sum(toks[i] == alone_t[i] for i in range(n)),
                           "logprobs_bitwise": sum(lps[i] == alone_l[i] for i in range(n)), "of": n,
                           "logprob_max_diff": max(max((abs(x - y) for x, y in zip(lps[i], alone_l[i])), default=0.0)
                                                   for i in range(n))}
        rec["batch_invariance"] = inv
        rec["batch_invariant"] = all(v["logprobs_bitwise"] == v["of"] and v["tokens_equal"] == v["of"]
                                     for v in inv.values())
        bk = min(8, max(batches))
        reps3 = [meth.run(P[:bk]) for _ in range(3)]
        rec["run_to_run_bitwise"] = all(r == reps3[0] for r in reps3[1:])
        rec["float64"] = float64_check(P[:bk], reps3[0][0], reps3[0][1], meth.dtype)
        times = {}
        for b in batches:
            meth.run(P[:b])
            ts = []
            for _ in range(reps):
                torch.cuda.synchronize()
                t = time.perf_counter()
                meth.run(P[:b])
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t)
            s = summary(ts)
            s["tokens_per_s"] = b * new / s["median"]
            s["ms_per_token_step"] = s["median"] / new * 1e3
            times[str(b)] = s
        rec["time_s"] = times
        if hasattr(meth, "close"):
            meth.close()
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {str(e)[:800]}"
        rec["traceback"] = traceback.format_exc()[-3000:]
    log(f"  {name}: " + json.dumps({k: rec.get(k) for k in ("batch_invariant", "run_to_run_bitwise", "error")},
                                   default=str), flush=True)
    return rec


def cmd_decode(a):
    import torch
    pin_precision()
    batches = [int(x) for x in a.batches.split(",")]
    out = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "prompt": a.prompt, "new": a.new,
           "reps": a.reps, "methods": []}
    for name in a.methods.split(","):
        out["methods"].append(decode_one(name, batches, a.prompt, a.new, a.reps, a.workdir))
        reset_torch()
    emit(out, a.json)
    print(table_decode(out))


def table_decode(out):
    lines = ["| method | dtype | batch | ms per token step median (p10 to p90) | tokens/s | run to run | batch invariant | float64 tokens equal |",
             "|---|---|---|---|---|---|---|---|"]
    for r in out["methods"]:
        if "error" in r:
            lines.append(f"| {r['method']} | | | {r['error'][:120]} | | | | |")
            continue
        f = r["float64"]
        for b, s in r["time_s"].items():
            lines.append(f"| {r['method']} | {r['dtype']} | {b} | {s['ms_per_token_step']:.3f} "
                         f"({s['p10'] / out['new'] * 1e3:.3f} to {s['p90'] / out['new'] * 1e3:.3f}) | "
                         f"{s['tokens_per_s']:.0f} | {'yes' if r['run_to_run_bitwise'] else 'NO'} | "
                         f"{'yes' if r['batch_invariant'] else 'NO'} | {f['tokens_equal']}/{f['requests']} |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- Modal: engine containers


def cmd_remote_engines(a):
    modal = _modal()
    sys.path.insert(0, HERE)
    import modal_serving as MS   # the same pins and base images, so Modal reuses the built layers

    plans = {
        "vllm": ["vllm:bfloat16", "vllm-bi:bfloat16", "vllm:float32", "vllm-bi:float32"],
        "sglang": ["sglang:bfloat16", "sglang-det:bfloat16:triton", "sglang-det:bfloat16:flashinfer"],
    }
    local = "truestar,eager:float32,eager-det:float32,eager:bfloat16,eager-det:bfloat16"
    os.makedirs(a.out, exist_ok=True)
    for engine in a.engines.split(","):
        if MS.BASE[engine]:
            image = modal.Image.from_registry(MS.BASE[engine], add_python="3.12")
        else:
            image = modal.Image.debian_slim(python_version="3.12")
        if MS.APT[engine]:
            image = image.apt_install(*MS.APT[engine])
        image = (image.uv_pip_install(*MS.PINS[engine])
                 .env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_LOGGING_LEVEL": "WARNING"})
                 .add_local_dir(os.path.join(ROOT, "src"), "/w/src")
                 .add_local_dir(os.path.join(ROOT, "scripts"), "/w/scripts"))
        app = modal.App(f"truestar-det-{engine}")

        @app.function(image=image, gpu="L4", timeout=a.timeout, serialized=True)
        def run(methods, local, batches, reps):
            import subprocess as sp, sys as _s, os as _o, json as _j
            res = {"processes": []}
            todo = ([(m, {}) for m in methods] + ([(local, {})] if local else []))
            for m, extra in todo:
                env = dict(_o.environ, PYTHONPATH="/w/src")
                if m.split(":")[0] == "vllm-bi":
                    env["VLLM_BATCH_INVARIANT"] = "1"
                cmd = [_s.executable, "/w/scripts/bench_determinism.py", "decode", "--methods", m,
                       "--batches", batches, "--reps", str(reps), "--workdir", "/tmp/det"]
                p = sp.run(cmd, cwd="/w", env=env, capture_output=True, text=True)
                so = p.stdout
                rec = {"methods": m, "exit": p.returncode, "stderr_tail": p.stderr[-3000:]}
                if "JSON_BEGIN" in so:
                    rec["result"] = _j.loads(so.split("JSON_BEGIN", 1)[1].split("JSON_END", 1)[0])
                else:
                    rec["stdout_tail"] = so[-3000:]
                res["processes"].append(rec)
            return res

        sys.stdout.reconfigure(encoding="utf-8")
        t0 = time.time()
        with app.run():
            res = run.remote(plans[engine], local if a.local else "", a.batches, a.reps)
        res["wall_s"] = time.time() - t0
        path = os.path.join(a.out, f"decode_{engine}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, default=str)
        for pr in res["processes"]:
            if "result" in pr:
                print(table_decode(pr["result"]))
            else:
                print(pr["methods"], "exit", pr["exit"], pr.get("stdout_tail", "")[-1500:], pr["stderr_tail"][-1500:])
        print(f"[remote-engines] {engine} wall {res['wall_s']:.0f} s -> {path}", flush=True)


def _modal():
    import pathlib
    home = pathlib.Path(os.path.expanduser("~"))
    for var, fname in (("MODAL_TOKEN_ID", "modal_token_id.txt"), ("MODAL_TOKEN_SECRET", "modal_token_secret.txt")):
        if var not in os.environ and (home / ".secrets" / fname).is_file():
            os.environ[var] = (home / ".secrets" / fname).read_text().strip()
    import modal
    return modal


def cmd_remote_ops(a):
    """``ops`` (and the local ``decode`` methods) in one Modal L4 container: the image of
    tools/modal_gpu.py (torch 2.11) plus torchvision and safetensors. Each command is its own process
    on the same GPU; the full JSON comes back (modal_gpu.py keeps only a stdout tail)."""
    modal = _modal()
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.11.0", "numpy==2.2.6", "pytest==8.3.3", "numba==0.68.1",
                          "onnx==1.17.0", "onnxscript", "onnxruntime")
             .pip_install("torchvision==0.26.0", "safetensors")
             .add_local_dir(os.path.join(ROOT, "src"), "/w/src")
             .add_local_dir(os.path.join(ROOT, "scripts"), "/w/scripts"))
    app = modal.App("truestar-det-ops")

    @app.function(image=image, gpu="L4", timeout=a.timeout, serialized=True)
    def run(cmds):
        # stdout is streamed line by line: Modal forwards the container's prints to the client as they
        # happen, so ROW_JSON lines reach the local log even if the container is stopped later
        import subprocess as sp, sys as _s, os as _o, json as _j, time as _t
        res = []
        for c in cmds:
            env = dict(_o.environ, PYTHONPATH="/w/src")
            t = _t.time()
            p = sp.Popen([_s.executable, "-u", "/w/scripts/bench_determinism.py"] + c, cwd="/w", env=env,
                         stdout=sp.PIPE, stderr=sp.DEVNULL, text=True)
            lines = []
            for line in p.stdout:
                lines.append(line)
                if line.startswith(("ROW_JSON", "[", "  ")):
                    print(line.rstrip()[:200000], flush=True)
            p.wait()
            so = "".join(lines)
            rec = {"cmd": c, "exit": p.returncode, "wall_s": _t.time() - t,
                   "log": chr(10).join(l for l in so.splitlines() if not l.startswith(("{", "ROW_JSON")))[-20000:]}
            if "JSON_BEGIN" in so:
                rec["result"] = _j.loads(so.split("JSON_BEGIN", 1)[1].split("JSON_END", 1)[0])
            res.append(rec)
        return res

    cmds = []
    if not a.skip_ops:
        c = ["ops", "--rounds", str(a.rounds)] + (["--rows", a.rows] if a.rows else [])
        cmds.append(c + (["--digest-only"] if a.digest_only else []))
    if a.decode:
        cmds.append(["decode", "--methods", a.decode, "--batches", a.batches, "--reps", str(a.reps),
                     "--workdir", "/tmp/det"])
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    with app.run():
        res = run.remote(cmds)
    os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
    with open(a.json, "w", encoding="utf-8") as f:
        json.dump({"wall_s": time.time() - t0, "processes": res}, f, indent=1, default=str)
    for r in res:
        print(r["cmd"][0], "exit", r["exit"], f"{r['wall_s']:.0f} s")
        if "result" in r:
            print(table_ops(r["result"]) if r["cmd"][0] == "ops" else table_decode(r["result"]))
        else:
            print(r["log"][-3000:])
    print(f"[remote-ops] wall {time.time() - t0:.0f} s -> {a.json}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("ops")
    o.add_argument("--rows", default="")
    o.add_argument("--tools", default="")
    o.add_argument("--rounds", type=int, default=21)
    o.add_argument("--digest-only", action="store_true")
    o.add_argument("--json")
    d = sub.add_parser("decode")
    d.add_argument("--methods", default="truestar,eager:float32,eager-det:float32")
    d.add_argument("--batches", default="1,8,32")
    d.add_argument("--prompt", type=int, default=32)
    d.add_argument("--new", type=int, default=64)
    d.add_argument("--reps", type=int, default=20)
    d.add_argument("--workdir", default=os.path.join(ROOT, "results", "det"))
    d.add_argument("--json")
    r = sub.add_parser("remote-engines")
    r.add_argument("--engines", default="vllm,sglang")
    r.add_argument("--out", default=os.path.join(ROOT, "results", "det"))
    r.add_argument("--batches", default="1,8,32")
    r.add_argument("--reps", type=int, default=20)
    r.add_argument("--timeout", type=int, default=3000)
    r.add_argument("--local", action="store_true", help="also run truestar and eager decode in the engine container")
    q = sub.add_parser("remote-ops")
    q.add_argument("--rows", default="")
    q.add_argument("--rounds", type=int, default=21)
    q.add_argument("--digest-only", action="store_true")
    q.add_argument("--skip-ops", action="store_true")
    q.add_argument("--decode", default="truestar,eager:float32,eager-det:float32,eager:bfloat16,eager-det:bfloat16")
    q.add_argument("--batches", default="1,8,32")
    q.add_argument("--reps", type=int, default=20)
    q.add_argument("--timeout", type=int, default=5400)
    q.add_argument("--json", default=os.path.join(ROOT, "results", "det", "ops_l4.json"))
    a = ap.parse_args(argv)
    {"ops": cmd_ops, "decode": cmd_decode, "remote-engines": cmd_remote_engines,
     "remote-ops": cmd_remote_ops}[a.cmd](a)


if __name__ == "__main__":
    main()
