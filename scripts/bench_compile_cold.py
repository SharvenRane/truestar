"""Where the cold compile time goes, per fair benchmark workload (empty caches, fresh process).

    python scripts/bench_compile_cold.py --device cuda [--rounds 3] [--env K=V ...] [--json out.json]
        [--batch 32] [--src before=<old src> after=src]
    python scripts/bench_compile_cold.py --one resnet18 --out r.json [--profile]   # one cold process

Each round of each workload runs in a new process with a new, empty TRUESTAR_CACHE_DIR (Triton's
binaries live under it, so they start cold too). Times, from the IR program in memory:
``first_result`` (compile_program plus the first call, verification included), and inside it:
tuning searches (their candidate compile and timing parts), cuBLAS duels, Triton compiles outside
the searches (the chosen configs of untuned launches), verification, and the rest (lowering, the
executor, moving data). The output sha256 is reported so arms can be compared bit for bit. The
models are bench_compile_cache.py's (small versions of the fair benchmark's).

torch.compile sides (``--torch-modes``, default ``default,max-autotune``): the same module and inputs
under ``torch.compile(mode=...)`` in a new process with new, empty TORCHINDUCTOR_CACHE_DIR and
TRITON_CACHE_DIR; ``first_result`` is the torch.compile call plus the first call (dynamo tracing,
inductor lowering, its Triton or C++ compiles and, for max-autotune, the kernel search), the
same quantity as Truestar's. Their arms are named ``torch_default`` and ``torch_max-autotune``.

``--warm`` (default on): right after each cold process, a second new process reads the same cache
directories (Truestar's kernel cache and tuned configs; inductor's FX graph, autotune and Triton
caches): the warm cache first result of every arm. ``--no-warm`` skips it. Workloads that are an IR
training program (``resnet18_train``) have no torch.compile side.

    python scripts/bench_compile_cold.py --device cuda --rounds 3 --json A1_compile_cold.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchspec as BS  # noqa: E402  (bench gate: per case preflight, child refusals)

WORKLOADS = ("mlp", "encoder", "resnet18", "decode")


def _patch_triton(acc):
    """Count Triton compiles and their summed wall time (they may overlap in a thread pool)."""
    from triton.runtime import jit
    orig = jit.JITFunction._do_compile
    lock = threading.Lock()

    def timed(self, *a, **k):
        t = time.perf_counter()
        try:
            return orig(self, *a, **k)
        finally:
            with lock:
                acc["n"] += 1
                acc["s"] += time.perf_counter() - t
    jit.JITFunction._do_compile = timed


def _resnet18():
    """torchvision's resnet18 layout written out (no torchvision needed, e.g. on a cloud GPU image)."""
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, cin, cout, stride):
            super().__init__()
            self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(cout)
            self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(cout)
            self.down = None
            if stride != 1 or cin != cout:
                self.down = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

        def forward(self, x):
            y = self.bn2(self.conv2(self.bn1(self.conv1(x)).relu()))
            return (y + (x if self.down is None else self.down(x))).relu()

    layers, cin = [nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(3, 2, 1)], 64
    for cout, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
        layers += [Block(cin, cout, stride), Block(cout, cout, 1)]
        cin = cout
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 1000)]
    return nn.Sequential(*layers)


def build(w, batch=0):
    import torch
    import torch.nn as nn
    if w == "resnet18_train":
        return _resnet18_train(batch)
    if w != "resnet18":
        from bench_compile_cache import build as b
        return b(w)
    g = torch.Generator().manual_seed(7)
    torch.manual_seed(0)
    m = _resnet18()
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.running_mean.normal_(0, 0.1, generator=g)
                mod.running_var.uniform_(0.5, 1.5, generator=g)
    return m, (torch.randn(batch or 2, 3, 224, 224, generator=g),), None


def _resnet18_train(batch):
    """The fair benchmark's resnet18 train row: cross entropy over 1000 classes and an AdamW step
    (its learning rate, betas, eps and weight decay), batch norm frozen (eval), float32. Returns the
    step program, its inputs and the update map."""
    import torch
    from truestar import ir
    from truestar import train as T
    m, (x,), _ = build("resnet18", batch)
    m = m.eval()
    g = torch.Generator().manual_seed(8)
    y = torch.randint(0, 1000, (x.shape[0],), generator=g)
    st = T.build_train_step(ir.import_module(m, (x,), name="resnet18_train"), T.CrossEntropy(),
                            T.AdamW(1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01), params=m)
    feed = [x, y, torch.tensor(1e-3, dtype=torch.float32)]
    for v in st.program.inputs[3:]:
        t = st.initial[v.name]
        feed.append(t.to(torch.float32) if t.is_floating_point() else t)
    return st.program, tuple(feed), {3 + k: 3 + k for k in range(len(st.program.outputs) - 3)}


def one(a):
    sys.path.insert(0, HERE)
    import torch
    from truestar import ir
    from truestar.compiler import compile_program
    from truestar.kernel import tune as ktune
    from truestar.kernel import compiler as kc
    acc = {"n": 0, "s": 0.0}
    if a.device == "cuda":
        _patch_triton(acc)
    m, ins, upd = build(a.one, a.batch)
    if isinstance(m, ir.Program):
        prog = m
    else:
        prog = ir.import_module(m.eval(), ins, name=a.one)
    dev = torch.device(a.device)
    xs = [t.to(dev) for t in ins]
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    prof = None
    if a.profile:
        import cProfile
        prof = cProfile.Profile()
        prof.enable()
    import contextlib
    region = contextlib.nullcontext() if a.no_lock else _region(dev)
    with region:
        sync()
        t1 = time.perf_counter()
        cp = compile_program(prog, a.device, a.dtype)
        t2 = time.perf_counter()
        refused = None
        try:
            outs = cp(xs, update=upd)
        except Exception as e:   # noqa: BLE001 (a refused first call still paid its compile and checks)
            from truestar.compiler import ProgramMismatchError
            if not isinstance(e, ProgramMismatchError):
                raise
            refused, outs = str(e)[:300], []
        sync()
        t3 = time.perf_counter()
    if prof is not None:
        prof.disable()
        import pstats
        import io
        s = io.StringIO()
        pstats.Stats(prof, stream=s).sort_stats("cumulative").print_stats(45)
        with open(a.out + ".prof.txt", "w") as f:
            f.write(s.getvalue())
    h = hashlib.sha256()
    for o in outs:
        h.update(o.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    log = ktune.stats.log
    searches = [r for r in log if "compile_seconds" in r]
    duels = [r for r in log if "library_ms" in r]
    res = {
        "workload": a.one, "device": a.device, "dtype": a.dtype,
        "compile_s": t2 - t1, "first_call_s": t3 - t2, "first_result_s": t3 - t1,
        "verify_s": cp.verify_seconds + cp.kernel_verify_seconds,
        "kernel_verify_s": cp.kernel_verify_seconds,
        "searches": len(searches),
        "search_s": sum(r["tune_seconds"] for r in searches),
        "search_compile_s": sum(r["compile_seconds"] for r in searches),
        "search_timing_s": sum(r["timing_seconds"] for r in searches),
        "candidates": sum(len(r["timed"]) for r in searches),
        "duels": len(duels), "duel_s": sum(r["tune_seconds"] for r in duels),
        "triton_compiles": acc["n"], "triton_compile_sum_s": acc["s"],
        "kernel_modules": kc.stats.misses + kc.stats.disk_hits, "kernel_memory_hits": kc.stats.memory_hits,
        "out_sha256": h.hexdigest() if refused is None else "refused", "refused": refused,
        "no_lock": bool(a.no_lock),     # timed without the GPU lock region (smoke rows)
        "step_ms": _step_ms(cp, xs, upd, sync, a.steps) if a.steps and refused is None else None,
        "search_log": [{k: r.get(k) for k in ("kernel", "plan", "sizes", "tune_seconds", "compile_seconds",
                                               "timing_seconds", "best_ms", "default_ms")}
                       | {"n": len(r["timed"]), "chosen_default": r["best_ms"] >= r["default_ms"]}
                       for r in searches],
    }
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


def one_torch(a):
    """One torch.compile cold (or warm) first result: the compile call plus the first call, synced."""
    sys.path.insert(0, HERE)
    import contextlib
    import torch
    m, ins, _ = build(a.one, a.batch)
    res = {"workload": a.one, "device": a.device, "dtype": a.dtype, "mode": a.torch_mode,
           "no_lock": bool(a.no_lock)}
    if not isinstance(m, torch.nn.Module):
        res["skipped"] = "an IR program, no torch module"
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        return
    dev = torch.device(a.device)
    dt = getattr(torch, a.dtype)
    m = m.eval().to(dev, dt)
    xs = [t.to(dev, dt) if t.is_floating_point() else t.to(dev) for t in ins]
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    with torch.no_grad():
        ref = m(*xs)
    from torch._dynamo.utils import counters
    region = contextlib.nullcontext() if a.no_lock else _region(dev)
    with region, torch.no_grad():
        sync()
        t1 = time.perf_counter()
        c = torch.compile(m, mode=None if a.torch_mode == "default" else a.torch_mode)
        if dev.type == "cuda":
            torch.compiler.cudagraph_mark_step_begin()
        outs = c(*xs)
        sync()
        t3 = time.perf_counter()
    outs = [o.detach().clone() for o in (outs if isinstance(outs, (tuple, list)) else (outs,))]
    refs = list(ref if isinstance(ref, (tuple, list)) else (ref,))
    h = hashlib.sha256()
    for o in outs:
        h.update(o.cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    res.update({
        "first_result_s": t3 - t1, "compile_s": None, "verify_s": 0.0, "kernel_verify_s": 0.0,
        "searches": 0, "search_s": 0.0, "search_compile_s": 0.0, "search_timing_s": 0.0, "candidates": 0,
        "duels": 0, "duel_s": 0.0, "triton_compiles": 0, "triton_compile_sum_s": 0.0,
        "fx_graph_cache_hit": counters["inductor"].get("fxgraph_cache_hit", 0),
        "fx_graph_cache_miss": counters["inductor"].get("fxgraph_cache_miss", 0),
        "max_abs_diff_vs_eager": max(float((o.double() - r.double()).abs().max()) for o, r in zip(outs, refs)),
        "out_sha256": h.hexdigest(), "refused": None,
        "step_ms": _torch_step_ms(c, xs, sync, dev, a.steps) if a.steps else None})
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


def _torch_step_ms(c, xs, sync, dev, rounds):
    import torch
    ts = []
    with torch.no_grad():
        for _ in range(3):
            if dev.type == "cuda":
                torch.compiler.cudagraph_mark_step_begin()
            c(*xs)
        for _ in range(rounds):
            sync()
            t = time.perf_counter()
            for _ in range(20):
                if dev.type == "cuda":
                    torch.compiler.cudagraph_mark_step_begin()
                c(*xs)
            sync()
            ts.append((time.perf_counter() - t) / 20 * 1e3)
    return statistics.median(ts)


def _region(dev):
    """The whole cold first result is the timed quantity (compiles, tuning, the float64 checks):
    under the PC GPU lock it runs inside a timed region (lock held, GPU idle), never in a cpu
    phase, which would move the float64 references to the CPU."""
    import contextlib
    if dev.type != "cuda":
        return contextlib.nullcontext()
    try:
        import truestar_bench_lock as BL
    except ImportError:
        return contextlib.nullcontext()
    import torch
    return BL.timed_region("cold first result", warm=lambda: torch.ones(1 << 20, device="cuda").sum())


def _step_ms(cp, xs, upd, sync, rounds):
    """Median over rounds of 20 calls of the compiled program after its first call (the configs
    the cold compile chose)."""
    ts = []
    for _ in range(3):
        cp(xs, update=upd)
    for _ in range(rounds):
        sync()
        t = time.perf_counter()
        for _ in range(20):
            cp(xs, update=upd)
        sync()
        ts.append((time.perf_counter() - t) / 20 * 1e3)
    return statistics.median(ts)


def raw_rounds(xs):
    """The raw samples of one arm and phase for benchspec: one list per round (the
    truestar_bench_stop.Row raw layout), each holding that round's first result seconds."""
    return [[float(x["first_result_s"])] for x in xs]


def orchestrate(a):
    """Every round runs each source tree once (a new process and an empty cache each), the order
    alternating between rounds, so the trees see the same machine state."""
    import random
    py = sys.executable
    # name=path[@K=V,K=V]: a source tree and the environment of its arm
    srcs = [x.split("=", 1) for x in a.src] or [["this", None]]
    arm_env = {}
    for x in srcs:
        if x[1] and "@" in x[1]:
            x[1], extra = x[1].split("@", 1)
            arm_env[x[0]] = dict(kv.split("=", 1) for kv in extra.split(","))
    # arms: (name, Truestar source tree or None, torch.compile mode or None)
    arms = [(name, src, None) for name, src in srcs]
    arms += [(f"torch_{m}", None, m) for m in (x for x in a.torch_modes.split(",") if x)]
    phases = ("cold", "warm") if a.warm else ("cold",)
    rows = []
    for w in a.workloads:
        runs = {(name, ph): [] for name, _, _ in arms for ph in phases}
        for r in range(a.rounds):
            order = list(arms)
            random.Random(r).shuffle(order)
            for name, src, mode in order:
                d = tempfile.mkdtemp(prefix=f"tscold_{w}_")
                env = dict(os.environ, TRUESTAR_CACHE_DIR=d)
                env.pop("TRITON_CACHE_DIR", None)
                if mode is not None:      # inductor's own caches, empty and private to this arm
                    env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(d, "inductor")
                    env["TRITON_CACHE_DIR"] = os.path.join(d, "triton")
                    env.pop("TORCHINDUCTOR_FORCE_DISABLE_CACHES", None)
                if src:
                    env["PYTHONPATH"] = os.pathsep.join([os.path.abspath(src), HERE])
                env.update({k: v for k, v in (x.split("=", 1) for x in a.env)})
                env.update(arm_env.get(name, {}))
                for ph in phases:         # warm: a new process on the caches the cold one filled
                    out = os.path.join(d, f"_{ph}.json")
                    cmd = [py, os.path.abspath(__file__), "--one", w, "--device", a.device, "--dtype", a.dtype,
                           "--out", out]
                    if mode is not None:
                        cmd += ["--torch-mode", mode]
                    if a.no_lock:
                        cmd.append("--no-lock")
                    if a.profile and mode is None:
                        cmd.append("--profile")
                    if a.steps:
                        cmd += ["--steps", str(a.steps)]
                    if a.batch:
                        cmd += ["--batch", str(a.batch)]
                    pre = BS.gate_case(f"{w} {name} {ph} round {r}")   # inside the gate: per case
                    p = _run(cmd, env, lock=not a.no_lock)
                    BS.check_child(p.returncode, f"{w} {name} {ph}")
                    if p.returncode:
                        print(p.stdout[-3000:], p.stderr[-6000:])
                        raise SystemExit(f"{w} ({name}, {ph}) failed")
                    res = json.load(open(out))
                    res["cache_dir"], res["src"], res["phase"] = d, name, ph
                    if pre is not None:
                        res["preflight"] = pre
                    if res.get("skipped"):
                        print(f"{w:9s} {name:8s} {ph}: skipped ({res['skipped']})", flush=True)
                        break
                    runs[(name, ph)].append(res)
                    if mode is not None:
                        extra = (f"fx graph cache hit {res['fx_graph_cache_hit']} miss {res['fx_graph_cache_miss']}  "
                                 f"max |diff| vs eager {res['max_abs_diff_vs_eager']:.1e}")
                    else:
                        extra = (f"searches {res['searches']} ({res['search_s']:.2f} s: compile "
                                 f"{res['search_compile_s']:.2f}, timing {res['search_timing_s']:.2f}, "
                                 f"{res['candidates']} candidates)  duels {res['duels']} ({res['duel_s']:.2f} s)  "
                                 f"triton compiles {res['triton_compiles']} (sum {res['triton_compile_sum_s']:.2f} s)  "
                                 f"verify {res['verify_s']:.2f} s (kernel {res['kernel_verify_s']:.2f})")
                    print(f"{w:9s} {name:8s} {ph} round {r}: first result {res['first_result_s']:.2f} s  {extra}  "
                          f"sha {res['out_sha256'][:12]}", flush=True)
        for name, _, mode in arms:
            for ph in phases:
                xs = runs[(name, ph)]
                if not xs:
                    continue
                shas = {x["out_sha256"] for x in xs}
                rows.append({"workload": w, "src": name, "phase": ph, "torch_mode": mode, "runs": xs,
                             "no_lock": bool(a.no_lock),
                             "median_first_result_s": statistics.median(x["first_result_s"] for x in xs),
                             "median_verify_s": statistics.median(x["verify_s"] for x in xs),
                             "bitwise_stable": len(shas) == 1, "sha256": sorted(shas),
                             "raw": raw_rounds(xs), "raw_unit": "s"})
                print(f"{w:9s} {name:8s} {ph} median first result {rows[-1]['median_first_result_s']:.2f} s  "
                      f"verify {rows[-1]['median_verify_s']:.2f} s  sha stable {len(shas) == 1}", flush=True)
        allsha = {x["out_sha256"] for name, _, mode in arms if mode is None for ph in phases
                  for x in runs[(name, ph)]}
        print(f"{w:9s} every Truestar tree, phase and round bitwise equal: {len(allsha) == 1}", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)
    if a.device == "cuda" and not a.no_lock and os.environ.get(BS.GATE_ENV) == "1":   # the harness checks the end
        d = drain_own_children(_LAST_EXIT[0])
        print(f"own GPU load drained {d['waited_s']:.1f} s after the last child "
              f"(utilization {d['util_pct']}%, idle {d['idle']})", flush=True)


# when the last child process of this run exited (time.monotonic), None before the first
_LAST_EXIT = [None]
# After a CUDA process exits the driver tears its context down: utilization reads 9 to 14% about
# 0.1 to 0.2 s after the exit, 0 before and after (L40S, nvidia-smi every 0.1 s, 2026-12-05). The
# harness's end check sampled right after the last child's exit: 0% first, then the end environment
# 14% in the same second (A1 PROVISIONAL "GPU 14-15% busy at the end of the run"), a race won or
# lost by tens of milliseconds.
DRAIN_MIN_S = 1.0       # after the last exit before any read counts
DRAIN_IDLE_READS = 3    # consecutive idle reads, DRAIN_POLL_S apart
DRAIN_POLL_S = 0.2
DRAIN_MAX_S = 10.0


def drain_own_children(last_exit, util=None, sleep=time.sleep, clock=time.monotonic):
    """Return once the GPU work of this run's own child processes (their context teardown) is over:
    at least DRAIN_MIN_S after the last exit, then DRAIN_IDLE_READS idle reads in a row
    (benchspec.IDLE_UTIL), at most DRAIN_MAX_S. It judges nothing: a GPU still busy after that is
    left to the harness's end check, which marks the run."""
    util = util or BS.gpu_util
    t0 = clock()
    if last_exit is not None and DRAIN_MIN_S - (t0 - last_exit) > 0:
        sleep(DRAIN_MIN_S - (t0 - last_exit))
    idle, u = 0, None
    while idle < DRAIN_IDLE_READS and clock() - t0 < DRAIN_MAX_S:
        u = util()
        if u is None:
            break
        idle = idle + 1 if u <= BS.IDLE_UTIL else 0
        if idle < DRAIN_IDLE_READS:
            sleep(DRAIN_POLL_S)
    return {"waited_s": clock() - t0, "util_pct": u, "idle": idle >= DRAIN_IDLE_READS}


def _run(cmd, env, lock=True):
    """A child that times its cold first result takes the lock turn of this job (gpulock.py)."""
    if not lock:
        try:
            return subprocess.run(cmd, env=env, capture_output=True, text=True)
        finally:
            _LAST_EXIT[0] = time.monotonic()
    try:
        sys.path.insert(0, HERE)
        import truestar_bench_lock as BL
        ctx = BL.hand_over("cold compile child")
    except ImportError:
        import contextlib
        ctx = contextlib.nullcontext()
    try:
        with ctx:
            return subprocess.run(cmd, env=env, capture_output=True, text=True)
    finally:
        _LAST_EXIT[0] = time.monotonic()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one")
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--batch", type=int, default=0, help="resnet18 only: batch size (default 2; the fair benchmark uses 32)")
    ap.add_argument("--steps", type=int, default=0, help="also time rounds of 20 steady calls")
    ap.add_argument("--workloads", nargs="*", default=list(WORKLOADS))
    ap.add_argument("--env", nargs="*", default=[])
    ap.add_argument("--src", nargs="*", default=[], help="name=path of a source tree (its src directory); "
                    "each round runs every tree, interleaved")
    ap.add_argument("--torch-modes", default="default,max-autotune",
                    help="torch.compile cold sides (comma list of modes; empty: none)")
    ap.add_argument("--torch-mode", default=None, help="internal: this --one process is a torch.compile side")
    ap.add_argument("--warm", action=argparse.BooleanOptionalAction, default=True,
                    help="also a warm cache first result per arm (a second process on the same caches)")
    ap.add_argument("--no-lock", action="store_true",
                    help="no GPU lock region around the timed first result (pytest smoke in a shared slot)")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.one and a.torch_mode:
        one_torch(a)
    elif a.one:
        one(a)
    else:
        orchestrate(a)


if __name__ == "__main__":
    main()
