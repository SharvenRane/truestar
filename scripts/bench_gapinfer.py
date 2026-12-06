"""Inference gap rows (gap wave 1): launch cost of ordinary calls, the fair bench
MLP float32 and resnet18 bfloat16 forwards, against PyTorch eager, eager CUDA graphs and
torch.compile max-autotune in this process, and JAX jit in a separate process on the same GPU.

    PYTHONPATH=src python scripts/bench_gapinfer.py --rows launch,mlp,resnet --json out.json

Method (every tool in one process, same GPU): a sample is G back to back calls then one device
sync, divided by G (G fixed per tool so a sample lasts about 20 ms); before every sample the tool
runs warm up calls for 0.5 s; tools run in a shuffled order inside each of ``--rounds`` rounds
(default 25); reported: median, p10 and p90 of the samples. Truestar runs as shipped (first call
verified against float64). Every output is compared with a float64 CPU run of the same module on
the same weights and inputs (max abs error over max |reference|). Truestar's own reruns are
compared bitwise, and so are the lean launch path's outputs against Triton's JIT launch path.

Rows:
  launch  ordinary calls with automatic graphs off (``graphs="off"``: every kernel launched from
          Python), lean launch on and off, and the automatic graph call, against eager, eager CUDA
          graph and torch.compile max-autotune: MLP 1024, 2048 x3, 1000 (ReLU) at batch
          3 and 64, and the coverage families of testing_hf at batch 3 (needs transformers)
  mlp     fair bench MLP 1024-4096-4096-1024 GELU tanh, batch 512, float32 (TF32 off)
  resnet  fair bench resnet18 batch 32 at 224, bfloat16, BN eval
  jax     JAX jit of the mlp and resnet rows (fb_jax.py) in its own venv (``--jax-python``)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import statistics
import subprocess
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fairbench"))
sys.path.insert(0, HERE)
import truestar_bench_stop as ST  # noqa: E402

LAST_STOP = {}


def _fresh_compile():
    """every case starts from a clean torch.compile state (scripts/bench_compile_state.py),
    before its torch.compile sides are built and outside every timer."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    from bench_compile_state import fresh_compile_state
    fresh_compile_state()


def pin_fp32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = True


def q(xs, f):
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(round(f * (len(s) - 1)))))]


def interleaved(tools, rounds=25, warm_s=0.5, sample_s=0.02, sync_each=False):
    """{name: [per call ms samples]} for {name: call}, shuffled order in each round. sync_each:
    every call of a sample is followed by a device sync (latency of one call, host included)."""
    if sync_each:
        tools = {n: (lambda f=f: (f(), torch.cuda.synchronize())) for n, f in tools.items()}
    G = {}
    for n, f in tools.items():
        for _ in range(3):
            f()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(5):
            f()
        torch.cuda.synchronize()
        est = max((time.perf_counter() - t) / 5, 1e-6)
        G[n] = int(min(1000, max(1, round(sample_s / est))))
    # rounds through truestar_bench_stop: every Truestar tool vs every baseline, early stop only when decisive
    row = ST.Row(list(tools), truestar=[n for n in tools if n.startswith("truestar") and "_before" not in n],
                 baselines=[n for n in tools if not n.startswith("truestar")],
                 max_rounds=rounds, seed=7, label="infer")
    for names in row.rounds(seed=7):
        got = {}
        for n in names:
            f = tools[n]
            t_end = time.perf_counter() + warm_s
            while time.perf_counter() < t_end:
                f()
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(G[n]):
                f()
            torch.cuda.synchronize()
            got[n] = [(time.perf_counter() - t) * 1e3 / G[n]]
        row.add_round(got)
    out = row.samples()
    LAST_STOP[("sync" if sync_each else "async")] = row.result()
    return {n: {"median_ms": statistics.median(v), "p10_ms": q(v, 0.1), "p90_ms": q(v, 0.9), "samples": len(v),
                "calls_per_sample": G[n]} for n, v in out.items()}


def rel_err(out, ref):
    o = out.detach().double().cpu()
    r = ref.detach().double().cpu()
    return float((o - r).abs().max() / r.abs().max().clamp_min(1e-300))


def eager_graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g.replay


def lean_toggle(on: bool):
    from truestar.kernel import compiler as KC
    KC._LEAN[0] = on


# ----------------------------------------------------------------------------- launch row


def small_mlp():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(1024, 2048), torch.nn.ReLU(), torch.nn.Linear(2048, 2048),
                               torch.nn.ReLU(), torch.nn.Linear(2048, 2048), torch.nn.ReLU(),
                               torch.nn.Linear(2048, 1000)).eval()


def launch_tools(cp, cpa, eager, xc):
    """The timed sides of one launch row: Truestar's ordinary call (graphs off) with the lean launch
    on and off, its automatic graph call, and the baselines the spec requires of an inference row
    (benchspec.REQUIRED["infer"]): eager, eager in a CUDA graph and torch.compile max-autotune, the
    compile built for this batch before any timing. Returns (tools, the compiled side's output)."""

    def ts_lean():
        cp(xc)

    def ts_jit():
        lean_toggle(False)
        cp(xc)
        lean_toggle(True)

    def eag():
        with torch.no_grad():
            return eager(*xc)
    _fresh_compile()
    # the eager graph is captured before torch.compile records its CUDA graph trees (as fair_row does)
    eg = eager_graph(eag)
    cm = torch.compile(eager, mode="max-autotune", dynamic=False)

    def cfwd():
        with torch.no_grad():
            return cm(*xc)
    c_out = cfwd()       # kept out of the graph's output pool: the next replay overwrites it
    c_out = c_out[0] if isinstance(c_out, (tuple, list)) else getattr(c_out, "last_hidden_state", c_out)
    c_out = c_out.detach().clone()
    cfwd()
    tools = {"truestar_ordinary_lean": ts_lean, "truestar_ordinary_jit": ts_jit,
             "truestar_auto_graphs": lambda: cpa(xc), "eager": eag, "eager_graph": eg,
             "compile_maxat": cfwd}
    return tools, c_out


def launch_case(name, model, x_example, xs_by_batch, dyn_max, rounds):
    """Rows of one model: ordinary Truestar (graphs off) lean on and off, auto graphs, against eager,
    eager CUDA graph and torch.compile max-autotune."""
    from truestar import ir
    from truestar.compiler import compile_program
    m64 = copy.deepcopy(model).double()
    ex64 = tuple(a.double() if a.is_floating_point() else a for a in x_example)
    prog = ir.import_module(m64, ex64, dynamic_shapes=({0: torch.export.Dim("B", min=1, max=dyn_max)},))
    cp = compile_program(prog, "cuda", "float32", graphs="off")
    cpa = compile_program(prog, "cuda", "float32")
    eager = copy.deepcopy(model).float().cuda().eval()
    rows = []
    for batch, xs in xs_by_batch:
        xc = [x.cuda() for x in xs]
        lean_toggle(True)
        o1 = [o.clone() for o in cp(xc)]          # verified first call
        o2 = [o.clone() for o in cp(xc)]          # lean launch (the second call fills the tables)
        o3 = [o.clone() for o in cp(xc)]
        lean_toggle(False)
        o4 = [o.clone() for o in cp(xc)]          # Triton's JIT launch path
        lean_toggle(True)
        bit = all(torch.equal(a, b) and torch.equal(a, c) and torch.equal(a, d) for a, b, c, d in zip(o1, o2, o3, o4))
        with torch.no_grad():
            ref = m64(*[x.double() if x.is_floating_point() else x for x in xs])
            e_out = eager(*xc)
        ref = ref[0] if isinstance(ref, (tuple, list)) else getattr(ref, "last_hidden_state", ref)
        e_out = e_out[0] if isinstance(e_out, (tuple, list)) else getattr(e_out, "last_hidden_state", e_out)
        err_ts, err_e = rel_err(o1[0], ref), rel_err(e_out, ref)
        cpa(xc)
        cpa(xc)

        tools, c_out = launch_tools(cp, cpa, eager, xc)
        err_c = rel_err(c_out, ref)
        t = interleaved(tools, rounds=rounds)
        ts = interleaved(tools, rounds=rounds, sync_each=True)
        row = {"case": name, "batch": batch, "kernels": cp.num_kernels, "bitwise_reruns_and_lean_vs_jit": bit,
               "err_truestar": err_ts, "err_eager": err_e, "err_compile_maxat": err_c, "times": t, "stop": dict(LAST_STOP),
               "ordinary_lean_vs_eager": t["eager"]["median_ms"] / t["truestar_ordinary_lean"]["median_ms"],
               "ordinary_jit_vs_eager": t["eager"]["median_ms"] / t["truestar_ordinary_jit"]["median_ms"],
               "times_synced": ts,
               "synced_lean_vs_eager": ts["eager"]["median_ms"] / ts["truestar_ordinary_lean"]["median_ms"],
               "synced_jit_vs_eager": ts["eager"]["median_ms"] / ts["truestar_ordinary_jit"]["median_ms"]}
        print(json.dumps({k: v for k, v in row.items() if not k.startswith("times")}), flush=True)
        for n, v in t.items():
            w = ts[n]
            print(f"    {n:26} pipelined {v['median_ms']:8.4f} ms [{v['p10_ms']:.4f}, {v['p90_ms']:.4f}]  synced "
                  f"{w['median_ms']:8.4f} ms [{w['p10_ms']:.4f}, {w['p90_ms']:.4f}]", flush=True)
        rows.append(row)
    return rows


def row_launch(args):
    pin_fp32()
    rows = []
    m = small_mlp()
    rows += launch_case("mlp 1024-2048x3-1000 relu", m, (torch.randn(2, 1024),),
                        [(3, (torch.randn(3, 1024),)), (64, (torch.randn(64, 1024),))], 512, args.rounds)
    if args.families:
        try:
            from truestar import testing_hf as T
            names = sorted(n for n in T.available(T.MODELS_2026) if n not in T.KNOWN_GAPS_2026)
            if args.families != "all":
                names = [n for n in names if n in args.families.split(",")]
        except Exception as e:  # noqa: BLE001
            print("families unavailable:", e)
            names = []
        for n in names:
            try:
                model, ex = T.build(n, batch=2)
                _, xs = T.build(n, batch=3, seed=5)
                rows += launch_case(n, model.eval(), ex, [(3, xs)], 64, max(10, args.rounds // 2))
            except Exception as e:  # noqa: BLE001
                print(f"{n}: ERROR {type(e).__name__}: {str(e).splitlines()[0][:200]}", flush=True)
                rows.append({"case": n, "error": f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"})
    return rows


# ----------------------------------------------------------------------------- fair bench rows


def fair_row(workload, cfg, args):
    _fresh_compile()
    import fb_models as M
    from truestar import ir
    from truestar.compiler import compile_program
    pin_fp32()
    bf = M.is_bf16(cfg)
    dt = torch.bfloat16 if bf else torch.float32
    m64, ins64, target = M.build(workload, cfg)
    ref = torch.from_numpy(M.reference(workload, cfg, copy.deepcopy(m64), ins64, target)["ref_out"])
    m = copy.deepcopy(m64).to(dt).cuda().eval()
    xs = [t.to("cuda", dt) for t in ins64]
    if workload == "resnet18":
        m = m.to(memory_format=torch.channels_last)
        xs = [x.contiguous(memory_format=torch.channels_last) for x in xs]

    def fwd():
        with torch.no_grad():
            return m(*xs)
    tools = {"eager": fwd}
    tools["eager_graph"] = eager_graph(fwd)
    t0 = time.perf_counter()
    cm = torch.compile(m, mode="max-autotune")

    def cfwd():
        with torch.no_grad():
            return cm(*xs)
    c_out = cfwd().clone()
    cfwd()
    compile_s = time.perf_counter() - t0
    tools["compile_maxat"] = cfwd
    m32 = copy.deepcopy(m64).float().eval()
    ex = tuple(t.float() for t in ins64)
    t0 = time.perf_counter()
    prog = ir.import_module(m32, ex, name=f"{workload}_{cfg}")
    cp = compile_program(prog, "cuda", "bfloat16" if bf else "float32")
    lst = [t.to("cuda", dt) for t in ins64]
    ts1 = cp(lst)[0].clone()
    ts_first_s = time.perf_counter() - t0
    ts2 = cp(lst)[0].clone()
    ts3 = cp(lst)[0].clone()          # automatic graph replay from here on
    bit = torch.equal(ts1, ts2) and torch.equal(ts1, ts3)
    tools["truestar"] = lambda: cp(lst)
    if workload == "mlp" and not bf:
        # before this branch: GELU contractions had no cuBLAS form (kernel/library.py), so they ran
        # the Triton tile; the same program compiled with that form disabled
        from truestar.kernel import library as KL
        real = KL._gelu_tanh_of
        KL._gelu_tanh_of = lambda *a: None
        try:
            cpb = compile_program(prog, "cuda", "float32")
            tb1 = cpb(lst)[0].clone()
            cpb(lst)
            cpb(lst)
        finally:
            KL._gelu_tanh_of = real
        tools["truestar_before"] = lambda: cpb(lst)
    gp = cp.graphed()
    gp(lst)
    gp(lst)
    tools["truestar_graph"] = lambda: gp(lst)
    errs = {"eager": rel_err(fwd(), ref), "compile_maxat": rel_err(c_out, ref), "truestar": rel_err(ts1, ref)}
    if "truestar_before" in tools:
        errs["truestar_before"] = rel_err(tb1, ref)
    t = interleaved(tools, rounds=args.rounds)
    flops = {"mlp": 2 * 512 * (1024 * 4096 + 4096 * 4096 + 4096 * 1024), "resnet18": 32 * 2 * 1.814e9}[workload]
    best_other = min((v["median_ms"], n) for n, v in t.items() if not n.startswith("truestar"))
    best_ts = min((v["median_ms"], n) for n, v in t.items() if n.startswith("truestar") and n != "truestar_before")
    row = {"case": f"{workload} {cfg}", "errors": errs, "truestar_bitwise_reruns": bit, "times": t,
           "stop": dict(LAST_STOP),
           "compile_maxat_s": compile_s, "truestar_first_result_s": ts_first_s,
           "best_other": best_other, "best_truestar": best_ts, "ratio": best_other[0] / best_ts[0],
           "truestar_tflops": flops / (best_ts[0] * 1e-3) / 1e12, "kernels": cp.num_kernels}
    try:
        cfgs = []
        for _, st in cp.plan.all_steps():
            ck = getattr(st, "ck", None)
            if ck is not None:
                for _, c, src in ck.launch_configs():
                    cfgs.append([st.name, ck.plan_kind, src, c])
        row["configs"] = cfgs
    except Exception as e:  # noqa: BLE001
        row["configs"] = str(e)
    print(json.dumps({k: v for k, v in row.items() if k not in ("times", "configs")}), flush=True)
    for n, v in t.items():
        print(f"    {n:26} {v['median_ms']:8.4f} ms  p10 {v['p10_ms']:8.4f}  p90 {v['p90_ms']:8.4f}", flush=True)
    return [row]


def row_jax(args):
    """fb_jax.py for the two fair rows, in the JAX venv, on the same GPU (this process idle)."""
    import numpy as np
    import fb_models as M
    data = os.path.join(args.work, "data")
    os.makedirs(data, exist_ok=True)
    rows = []
    for w, c in (("mlp", "infer_fp32"), ("resnet18", "infer_bf16")):
        path = os.path.join(data, f"{w}__{c}.npz")
        if not os.path.exists(path):
            m, ins, target = M.build(w, c)
            d = {f"in_{i}": t.numpy() for i, t in enumerate(ins)}
            if target is not None:
                d["target"] = target.numpy()
            for n, t in m.state_dict().items():
                d["w__" + n] = t.numpy()
            d.update(M.reference(w, c, m, ins, target))
            np.savez(path, **d)
        out = os.path.join(args.work, f"jax_{w}_{c}.json")
        env = dict(os.environ, FB_NO_GATE="1", XLA_PYTHON_CLIENT_PREALLOCATE="false")
        p = subprocess.run([args.jax_python, os.path.join(HERE, "fairbench", "fb_jax.py"), "--workload", w, "--cfg", c,
                            "--tool", "jax_jit", "--phase", "cold", "--data", data, "--out", out],
                           capture_output=True, text=True, env=env)
        if p.returncode != 0 or not os.path.exists(out):
            print("jax failed", w, c, p.stdout[-1500:], p.stderr[-3000:], flush=True)
            rows.append({"case": f"jax {w} {c}", "error": p.stderr[-500:]})
            continue
        r = json.load(open(out))
        keep = {"case": f"jax {w} {c}", "pipelined_ms": r.get("timing", {}).get("pipelined_ms"),
                "errors": r.get("errors"), "versions": r.get("versions")}
        print(json.dumps(keep), flush=True)
        rows.append(keep)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="launch,mlp,resnet")
    ap.add_argument("--rounds", type=int, default=25)
    ap.add_argument("--families", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--jax-python", default="")
    ap.add_argument("--work", default="/tmp/gapinfer")
    a = ap.parse_args()
    print(f"torch {torch.__version__}, {torch.cuda.get_device_name()}", flush=True)
    rows = []
    for r in a.rows.split(","):
        if r == "launch":
            rows += row_launch(a)
        elif r == "mlp":
            rows += fair_row("mlp", "infer_fp32", a)
        elif r == "mlpbf16":
            rows += fair_row("mlp", "infer_bf16", a)
        elif r == "resnet":
            rows += fair_row("resnet18", "infer_bf16", a)
        elif r == "resnetfp32":
            rows += fair_row("resnet18", "infer_fp32", a)
        elif r == "jax":
            rows += row_jax(a)
    print("SUMMARY", flush=True)
    for r in rows:
        if "error" in r:
            print("  ", r["case"], "ERROR", flush=True)
        elif "times_synced" in r:
            print(f"  {r['case'][:28]:28} b{r['batch']:<3} k{r['kernels']:<4} synced lean/eager {r['synced_lean_vs_eager']:.2f} "
                  f"jit/eager {r['synced_jit_vs_eager']:.2f}  pipelined lean/eager {r['ordinary_lean_vs_eager']:.2f} "
                  f"jit/eager {r['ordinary_jit_vs_eager']:.2f} bit {r['bitwise_reruns_and_lean_vs_jit']}", flush=True)
        elif "times" in r:
            print(f"  {r['case']} ratio {r['ratio']:.3f} best {r['best_truestar']} other {r['best_other']} "
                  f"tflops {r['truestar_tflops']:.1f} errs {r['errors']} bit {r['truestar_bitwise_reruns']}", flush=True)
            for n, v in r["times"].items():
                print(f"      {n:18} {v['median_ms']:.4f} [{v['p10_ms']:.4f}, {v['p90_ms']:.4f}]", flush=True)
        else:
            print("  ", json.dumps(r)[:400], flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1, default=str)


if __name__ == "__main__":
    main()
