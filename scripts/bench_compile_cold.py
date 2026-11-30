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
    region = _region(dev)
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
        "step_ms": _step_ms(cp, xs, upd, sync, a.steps) if a.steps and refused is None else None,
        "search_log": [{k: r.get(k) for k in ("kernel", "plan", "sizes", "tune_seconds", "compile_seconds",
                                               "timing_seconds", "best_ms", "default_ms")}
                       | {"n": len(r["timed"]), "chosen_default": r["best_ms"] >= r["default_ms"]}
                       for r in searches],
    }
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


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
    rows = []
    for w in a.workloads:
        runs = {name: [] for name, _ in srcs}
        for r in range(a.rounds):
            order = list(srcs)
            random.Random(r).shuffle(order)
            for name, src in order:
                d = tempfile.mkdtemp(prefix=f"tscold_{w}_")
                env = dict(os.environ, TRUESTAR_CACHE_DIR=d)
                env.pop("TRITON_CACHE_DIR", None)
                if src:
                    env["PYTHONPATH"] = os.pathsep.join([os.path.abspath(src), HERE])
                env.update({k: v for k, v in (x.split("=", 1) for x in a.env)})
                env.update(arm_env.get(name, {}))
                out = os.path.join(d, "_cold.json")
                cmd = [py, os.path.abspath(__file__), "--one", w, "--device", a.device, "--dtype", a.dtype,
                       "--out", out]
                if a.profile:
                    cmd.append("--profile")
                if a.steps:
                    cmd += ["--steps", str(a.steps)]
                if a.batch:
                    cmd += ["--batch", str(a.batch)]
                p = _run(cmd, env)
                if p.returncode:
                    print(p.stdout[-3000:], p.stderr[-6000:])
                    raise SystemExit(f"{w} ({name}) failed")
                res = json.load(open(out))
                res["cache_dir"], res["src"] = d, name
                runs[name].append(res)
                print(f"{w:9s} {name:8s} round {r}: first result {res['first_result_s']:.2f} s  searches "
                      f"{res['searches']} ({res['search_s']:.2f} s: compile {res['search_compile_s']:.2f}, timing "
                      f"{res['search_timing_s']:.2f}, {res['candidates']} candidates)  duels {res['duels']} "
                      f"({res['duel_s']:.2f} s)  triton compiles {res['triton_compiles']} (sum "
                      f"{res['triton_compile_sum_s']:.2f} s)  verify {res['verify_s']:.2f} s (kernel "
                      f"{res['kernel_verify_s']:.2f})  sha {res['out_sha256'][:12]}", flush=True)
        for name, _ in srcs:
            xs = runs[name]
            shas = {x["out_sha256"] for x in xs}
            rows.append({"workload": w, "src": name, "runs": xs,
                         "median_first_result_s": statistics.median(x["first_result_s"] for x in xs),
                         "median_verify_s": statistics.median(x["verify_s"] for x in xs),
                         "bitwise_stable": len(shas) == 1, "sha256": sorted(shas)})
            print(f"{w:9s} {name:8s} median first result {rows[-1]['median_first_result_s']:.2f} s  verify "
                  f"{rows[-1]['median_verify_s']:.2f} s  sha stable {len(shas) == 1}", flush=True)
        allsha = {x["out_sha256"] for name, _ in srcs for x in runs[name]}
        print(f"{w:9s} every tree and round bitwise equal: {len(allsha) == 1}", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)


def _run(cmd, env):
    """A child that times its cold first result takes the lock turn of this job (gpulock.py)."""
    try:
        sys.path.insert(0, HERE)
        import truestar_bench_lock as BL
        ctx = BL.hand_over("cold compile child")
    except ImportError:
        import contextlib
        ctx = contextlib.nullcontext()
    with ctx:
        return subprocess.run(cmd, env=env, capture_output=True, text=True)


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
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.one:
        one(a)
    else:
        orchestrate(a)


if __name__ == "__main__":
    main()
