"""Static counts of the small Veloformer flow matching training step: Truestar's compiled plan (kernels, library
calls, host steps, random steps, fallbacks, per kernel ops) against the kernels torch.compile generates
for the same step (torch._inductor.metrics). One step each, no timing loop; the first call phases are
printed (build, first call = compile + float64 check, a second resolution's first call).

    PYTHONPATH=src python scripts/velo_plan_counts.py --device cuda --json out.json
"""

import argparse
import collections
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from velo_step_bench import leaves, torch_velo, unflat  # noqa: E402

import truestar  # noqa: E402
from truestar import Tensor, nn, ops, optim  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--channels", type=int, default=4)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-torch", action="store_true")
    ap.add_argument("--torch-mode", default="default", help="torch.compile mode for the kernel count (default: no autotune candidates counted)")
    ap.add_argument("--list", action="store_true", help="print every kernel's ops")
    ap.add_argument("--json")
    a = ap.parse_args()
    dev = a.device
    net = nn.Veloformer(channels=a.channels, dim=a.dim, depth=a.depth, heads=a.heads, patch=2, freq_dim=256, classes=10)
    globals().update(NET=net)

    @truestar.native(seed=7)
    def loss(p: NET.spec, x0: Tensor["B", a.channels, "2*h", "2*w"], y: Tensor["B", "i64"]):
        t = nn.flow_timesteps(x0.shape[0], shift=3.0)
        noise = ops.randn_like(x0)
        xt, v = nn.flow_interpolate(x0, noise, t)
        return nn.mse(NET(p, xt, t, y), v)

    def to(tr):
        return {k: to(v) for k, v in tr.items()} if isinstance(tr, dict) else tr.to(dev)
    p0 = net.init(seed=1, rules={"*ada*": nn.normal(0.02), "final.*": nn.normal(0.02)})
    g = torch.Generator().manual_seed(0)
    x0 = torch.randn(a.batch, a.channels, a.size, a.size, generator=g).to(dev)
    x1 = torch.randn(a.batch, a.channels, a.size, 2 * a.size, generator=g).to(dev)
    y = torch.randint(0, 10, (a.batch,), generator=g).to(dev)
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    out = {"config": vars(a)}
    t0 = time.perf_counter()
    step = truestar.train_step(loss, optim.AdamW(lr=1e-4), executor=dev)
    ts = step.init(to(p0))
    out["build_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    ts, _ = step(ts, x0, y)
    sync()
    out["first_call_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    ts, _ = step(ts, x0, y)
    sync()
    out["second_call_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    ts, _ = step(ts, x1, y)
    sync()
    out["other_resolution_first_call_s"] = time.perf_counter() - t0
    progs = list(getattr(step.executor, "programs", []) or [])
    out["programs"] = len(progs)
    rows = []
    for cp in progs:
        rep = cp.report
        c = rep.counts()
        rows.append({"program": rep.program, "counts": c, "compile_s": rep.compile_seconds,
                     "kernel_cache": rep.kernel_cache,
                     "kernel_ops": [k["ops"] for k in rep.kernels],
                     "library": [e.get("ops") for e in rep.library],
                     "fallbacks": [e.get("ops") for e in rep.fallbacks]})
        print(f"truestar {rep.program}: {c} compile {rep.compile_seconds:.1f} s cache {rep.kernel_cache}")
        hist = collections.Counter(len(k["ops"]) for k in rep.kernels)
        print("  ops per kernel histogram", dict(sorted(hist.items())))
        if a.list:
            for k in rep.kernels:
                print("  K", " ".join(k["ops"]))
            for e in rep.library:
                print("  L", e.get("ops"))
    out["truestar"] = rows
    print(f"first call {out['first_call_s']:.1f} s, second {out['second_call_s']:.3f} s, other resolution first "
          f"call {out['other_resolution_first_call_s']:.1f} s")
    if not a.no_torch:
        from torch._inductor import metrics
        params = {k: v.clone().requires_grad_(True) for k, v in leaves(to(p0)).items()}
        topt = torch.optim.AdamW(params.values(), lr=1e-4)

        def torch_loss(x0, y):
            t = torch.sigmoid(torch.randn(x0.shape[0], device=x0.device))
            t = 3 * t / (1 + 2 * t)
            noise = torch.randn_like(x0)
            tb = t[:, None, None, None]
            return torch.nn.functional.mse_loss(torch_velo(net, unflat(params), (1 - tb) * x0 + tb * noise, t, y),
                                                noise - x0)
        comp = torch.compile(torch_loss, mode=a.torch_mode)
        opt_step = torch.compile(topt.step, mode=a.torch_mode)
        metrics.reset()
        t0 = time.perf_counter()
        topt.zero_grad(set_to_none=True)
        comp(x0, y).backward()
        opt_step()
        sync()
        out["torch_compile_first_call_s"] = time.perf_counter() - t0
        out["torch_generated_kernels"] = metrics.generated_kernel_count
        out["torch_kernel_launches_note"] = "generated kernels of forward, backward and optimizer graphs, plus extern mm / attention calls not counted"
        print(f"torch.compile: generated kernels {metrics.generated_kernel_count}, first call "
              f"{out['torch_compile_first_call_s']:.1f} s")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=str)


if __name__ == "__main__":
    main()
