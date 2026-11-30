"""Warm start: time to the first result in a new process, against torch.compile and JAX caches.

    python scripts/bench_warm_start.py --fb D:/dev/truestar-research/FAIR_BENCH_2026_11 \\
        --src new=src --src base=<old src> --out results.json [--rows mlp:infer_fp32,...] [--reps 7]

Rows and models are the fair benchmark's (FAIR_BENCH_2026_11/scripts/fb_models.py: same seeds,
same float64 references in its data/ directory). Every (row, tool) gets fresh cache directories;
one ``cold`` process fills them, then ``--reps`` ``warm`` processes reuse them, one at a time,
each started only when nvidia-smi shows the GPU under ``--busy`` percent.

Tools:

* ``ts_tsx:<src>``: Truestar, restarted from the program it exported (``.tsx``), the documented
  restart path. Timed from the loaded data on the device: load the .tsx, compile_program, first
  call, sync. ``warm_new`` processes feed other values (a new batch; a training run restarted
  from another checkpoint: every parameter and optimizer state moved), ``warm_same`` the values
  the cold process verified.
* ``ts_import:<src>``: Truestar through the PyTorch importer, the fair benchmark's own worker
  (fb_torch.py --tool truestar): import truestar, torch.export, compile, first call.
* ``compile_default`` / ``compile_maxat``: torch.compile through fb_torch.py; the warm process
  has the same TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR (FX graph cache, AOTAutograd cache
  and autotune results on, PyTorch's defaults), so it loads every compiled graph from disk.
* ``jax``: fb_jax.py in the WSL venv ``bench`` with the persistent compilation cache
  (min compile time and entry size 0).

``first_result_s`` is each tool's own time to first result after its framework import and the
data transfer (fb_torch.py and fb_jax.py: ``time_to_first_result_s``; Truestar's fb_torch row
counts ``import truestar`` in it, the tsx tool reports it apart as ``import_s``).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time

T_PROC = time.perf_counter()
HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------- tsx worker


def worker(a):
    """One Truestar .tsx process: cold (export, save, compile, verified first call) or warm."""
    import torch
    t_torch = time.perf_counter() - T_PROC
    sys.path.insert(0, os.path.join(a.fb, "scripts"))
    import fb_models as M
    w, cfg = a.row.split(":")
    res = {"row": a.row, "phase": a.phase, "import_torch_s": t_torch}
    t0 = time.perf_counter()
    from truestar import compile_cache as CC
    from truestar.compiler import compile_program
    from truestar.ir import serialize
    res["import_s"] = time.perf_counter() - t0
    bf = M.is_bf16(cfg)
    dt = torch.bfloat16 if bf else torch.float32
    tsdt = "bfloat16" if bf else "float32"
    train = cfg.startswith("train")
    tsx, feed_path, meta_path = (os.path.join(a.dir, n) for n in ("prog.tsx", "feed.pt", "meta.json"))
    if a.phase == "cold":
        import copy
        from truestar import ir
        m64, ins64, target = M.build(w, cfg)
        m32 = copy.deepcopy(m64).to(torch.float32).eval()
        ex = tuple(t.to(torch.float32) if t.is_floating_point() else t for t in ins64)
        prog = ir.import_module(m32, ex, name=f"{w}_{cfg}")
        upd = {}
        if train:
            from truestar import train as T
            loss = T.MSE() if w == "tel" else T.CrossEntropy()
            opt = T.SGD(M.SGD_LR, momentum=M.SGD_MOM) if "sgd" in cfg else \
                T.AdamW(M.LR, betas=M.BETAS, eps=M.EPS, weight_decay=M.WD)
            st = T.build_train_step(prog, loss, opt, params=m32)
            prog = st.program
            feed = []
            for i, v in enumerate(prog.inputs):
                if i == 0:
                    feed.append(ex[0])
                elif i == 1:
                    feed.append(target if w != "tel" else target.to(torch.float32))
                elif v.name == "lr":
                    feed.append(torch.tensor(M.SGD_LR if "sgd" in cfg else M.LR, dtype=torch.float32))
                else:
                    t = st.initial[v.name]
                    feed.append(t.to(torch.float32) if t.is_floating_point() else t)
            upd = {3 + k: 3 + k for k in range(len(prog.outputs) - 3)}
        else:
            feed = [t.to(dt) if t.is_floating_point() else t for t in ins64]
        serialize.save(prog, tsx)
        torch.save(feed, feed_path)
        json.dump({"update": upd}, open(meta_path, "w"))
    upd = {int(k): v for k, v in json.load(open(meta_path))["update"].items()}
    feed = torch.load(feed_path)
    if a.phase == "warm_new":       # another batch, or a restart from another checkpoint
        g = torch.Generator().manual_seed(99)
        new = []
        for i, t in enumerate(feed):
            if not t.is_floating_point():
                new.append(torch.randint(0, 1000 if w != "tel" else 2, t.shape, generator=g) if i == 1 else t)
            elif train and i == 2:   # the learning rate
                new.append(t)
            else:
                new.append((t.float() + 0.05 * torch.randn(t.shape, generator=g)).to(t.dtype))
        feed = new
    xs = [t.to("cuda") for t in feed]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    prog = serialize.load(tsx).program
    t1 = time.perf_counter()
    cp = compile_program(prog, "cuda", tsdt)
    t2 = time.perf_counter()
    outs = cp(list(xs), update=upd or None)
    torch.cuda.synchronize()
    t3 = time.perf_counter()
    res.update(load_s=t1 - t0, compile_s=t2 - t1, first_call_s=t3 - t2, first_result_s=t3 - t0,
               process_to_first_result_s=t3 - T_PROC, cache=dict(cp.compile_cache),
               verify_s=cp.verify_seconds + cp.kernel_verify_seconds, sympy_imported="sympy" in sys.modules)
    try:
        import triton
        res["triton"] = triton.__version__
    except ImportError:
        pass
    res["out_digest"] = CC.tensor_digest(outs)
    # after the timer: the same call unchecked (bitwise check of a hit) and float64 errors
    if a.phase != "cold":
        xs2 = [t.to("cuda") for t in feed]
        ref = compile_program(serialize.load(tsx).program, "cuda", tsdt, verify="off")(list(xs2), update=upd or None)
        res["bitwise_equal_unchecked"] = CC.tensor_digest(ref) == res["out_digest"]
    if not train:
        m64, _, _ = M.build(w, cfg)
        with torch.no_grad():
            r = m64(*[t.to(torch.float64) if t.is_floating_point() else t for t in feed])
        r = r[0] if isinstance(r, tuple) else r
        o = outs[0].double().cpu()
        res["max_err_rel"] = float((o - r).abs().max() / r.abs().max())
    json.dump(res, open(a.out, "w"), indent=1)


# ----------------------------------------------------------------------------- orchestrator


def gpu_busy() -> float:
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
        return float(p.stdout.strip().splitlines()[0])
    except Exception:   # noqa: BLE001
        return 0.0


def wait_idle(busy, log):
    waited = 0.0
    while True:
        u = [gpu_busy() for _ in range(3)]
        if max(u) < busy:
            return waited
        if waited == 0.0:
            log(f"  gpu busy {u}, waiting")
        time.sleep(5)
        waited += 5


def to_wsl(p):
    p = os.path.abspath(p).replace("\\", "/")
    return "/mnt/" + p[0].lower() + p[2:]


def run_one(a, row, tool, phase, d, srcs, log):
    w, cfg = row.split(":")
    out = os.path.join(d, f"{phase}_{int(time.time() * 1000)}.json")
    env = dict(os.environ)
    env.pop("TRITON_CACHE_DIR", None)
    fbs = os.path.join(a.fb, "scripts")
    kind, _, src = tool.partition(":")
    if kind == "ts_tsx":
        env.update(PYTHONPATH=srcs[src], TRUESTAR_CACHE_DIR=os.path.join(d, "truestar"))
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--fb", a.fb, "--row", row,
               "--phase", phase, "--dir", d, "--out", out]
    elif kind in ("ts_import", "compile_default", "compile_maxat"):
        env.update(TRUESTAR_CACHE_DIR=os.path.join(d, "truestar"), TRITON_CACHE_DIR=os.path.join(d, "triton"),
                   TORCHINDUCTOR_CACHE_DIR=os.path.join(d, "inductor"))
        if kind == "ts_import":
            env["PYTHONPATH"] = srcs[src]
        cmd = [sys.executable, os.path.join(fbs, "fb_torch.py"), "--workload", w, "--cfg", cfg,
               "--tool", "truestar" if kind == "ts_import" else kind, "--phase", "cold" if phase == "cold" else "warm",
               "--data", os.path.join(a.fb, "data"), "--out", out, "--rounds", "1", "--calls", "5"]
    elif kind == "jax" and a.jax_python:      # Linux: JAX in its own venv next to this one
        env["JAX_COMPILATION_CACHE_DIR"] = os.path.join(d, "jax")
        env.pop("PYTHONPATH", None)
        cmd = [a.jax_python, os.path.join(fbs, "fb_jax.py"), "--workload", w, "--cfg", cfg, "--tool", "jax_jit",
               "--phase", "cold" if phase == "cold" else "warm", "--data", os.path.join(a.fb, "data"),
               "--out", out, "--rounds", "1", "--calls", "5"]
    elif kind == "jax":
        cache = "/tmp/gapwarm_jax_" + os.path.basename(d)
        if phase == "cold":
            subprocess.run(["wsl", "-d", "Ubuntu", "--", "rm", "-rf", cache])
        cmd = ["wsl", "-d", "Ubuntu", "--", "env", f"JAX_COMPILATION_CACHE_DIR={cache}", "bash",
               to_wsl(os.path.join(fbs, "wsl_run.sh")), "jax", "--workload", w, "--cfg", cfg, "--tool", "jax_jit",
               "--phase", "cold" if phase == "cold" else "warm", "--data", to_wsl(os.path.join(a.fb, "data")),
               "--out", to_wsl(out), "--rounds", "1", "--calls", "5"]
    else:
        raise ValueError(tool)
    waited = wait_idle(a.busy, log)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=a.timeout)
    wall = time.perf_counter() - t0
    try:
        r = json.load(open(out))
    except (OSError, ValueError):
        r = {"error": f"exit {p.returncode}: {p.stderr[-2000:]}"}
    r.update(wall_s=wall, gate_wait_s=waited, gpu_busy_after=gpu_busy())
    if r.get("error"):
        log(f"  {row} {tool} {phase} ERROR {str(r['error'])[:300]}")
    return r


def first_result(r):
    return r.get("first_result_s", r.get("time_to_first_result_s"))


def orchestrate(a):
    srcs = dict(s.split("=", 1) for s in a.src)
    srcs = {k: os.path.abspath(v) for k, v in srcs.items()}
    tools = [t for t in a.tools.split(",") if t]
    tools = [t for t in tools if ":" not in t or t.split(":")[1] in srcs] + \
        [f"{t}:{s}" for t in tools if t in ("ts_tsx", "ts_import") for s in srcs]
    tools = [t for t in tools if t not in ("ts_tsx", "ts_import")]
    root = a.workdir or tempfile.mkdtemp(prefix="gapwarm_")
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    logf = open(a.out + ".log", "a")

    def log(m):
        line = time.strftime("%H:%M:%S ") + m
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()
    for row in a.rows.split(","):
        entries = {}
        for tool in tools:
            key = f"{row}|{tool}"
            if key in res and not res[key].get("cold", {}).get("error"):
                continue
            d = os.path.join(root, key.replace(":", "_").replace("|", "__"))
            os.makedirs(d, exist_ok=True)
            log(f"{row} {tool}: cold")
            entries[tool] = (key, d, {"cold": run_one(a, row, tool, "cold", d, srcs, log)})
        # warm processes of every tool of the row in one shuffled order, so the trees and tools
        # are interleaved (each still reads only its own cache directories)
        order = []
        for tool, (key, d, entry) in entries.items():
            if entry["cold"].get("error"):
                continue
            phases = a.phases.split(",") if tool.startswith("ts_tsx") else ["warm"]
            order += [(tool, ph) for ph in phases for _ in range(a.reps)]
        random.Random(7).shuffle(order)
        for tool, ph in order:
            key, d, entry = entries[tool]
            entry.setdefault(ph, []).append(run_one(a, row, tool, ph, d, srcs, log))
        for tool, (key, d, entry) in entries.items():
            for ph in [k for k in entry if k.startswith("warm") and not k.endswith("_summary")]:
                xs = [first_result(r) for r in entry[ph] if first_result(r) is not None]
                if xs:
                    entry[ph + "_summary"] = {"median": statistics.median(xs), "min": min(xs), "max": max(xs),
                                              "n": len(xs)}
                    log(f"  {row} {tool} {ph}: median {statistics.median(xs):.3f} s [{min(xs):.3f}, "
                        f"{max(xs):.3f}] n={len(xs)}")
            res[key] = entry
        json.dump(res, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--fb", required=True)
    ap.add_argument("--row")
    ap.add_argument("--phase")
    ap.add_argument("--dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", action="append", default=[])
    ap.add_argument("--rows", default="mlp:infer_fp32,tel:infer_fp32,resnet18:infer_fp32,attn:bf16_causal,"
                                      "mlp:train_sgd_fp32,mlp:train_fp32")
    ap.add_argument("--tools", default="ts_tsx,ts_import,compile_default,compile_maxat,jax")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--phases", default="warm_new,warm_same", help="warm phases of the ts_tsx tools")
    ap.add_argument("--busy", type=float, default=20.0)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--workdir", default="")
    ap.add_argument("--jax-python", default="", help="run fb_jax.py with this interpreter instead of WSL")
    a = ap.parse_args()
    if a.worker:
        worker(a)
    else:
        orchestrate(a)


if __name__ == "__main__":
    main()
