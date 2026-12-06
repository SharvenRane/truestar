"""Image size sweep: one Truestar dynamic compile against torch.compile(dynamic=True) and
torch.compile with mark_dynamic on a small resnet (shapes03, docs/DYNAMIC_SHAPES.md).

Each arm runs in its own process with empty caches: ``python scripts/bench_dynspatial.py --arm truestar``
(or ``dynamic``, ``mark``, ``eager``). It prints one JSON line: compiles (Truestar compiles, or torch
graph compiles counted by dynamo), seconds to all first results, and per size the median steady step
in milliseconds. ``--report a.json b.json ...`` prints the table. Author: Sharven Rane.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time

SIZES = [(32, 32), (48, 64), (64, 64), (80, 56), (96, 96), (112, 128), (128, 128), (144, 100), (160, 160),
         (192, 176), (224, 224), (256, 256)]


def _sync(dev):
    import torch
    if dev == "cuda":
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["truestar", "dynamic", "mark", "eager"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--sizes", type=int, default=len(SIZES))
    ap.add_argument("--report", nargs="*")
    a = ap.parse_args()
    if a.report:
        return report(a.report)
    tmp = tempfile.mkdtemp(prefix=f"dynspatial_{a.arm}_")
    os.environ["TRUESTAR_CACHE_DIR"] = os.path.join(tmp, "ts")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(tmp, "inductor")
    os.environ["TRITON_CACHE_DIR"] = os.path.join(tmp, "triton")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
    import torch
    from test_dynamic_spatial import small_resnet
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = a.device
    net = small_resnet().to(dev)
    g = torch.Generator().manual_seed(0)
    xs = [torch.randn(a.batch, 3, h, w, generator=g).to(dev) for h, w in SIZES[:a.sizes]]
    compiles = 0
    t_phase = time.perf_counter()
    if a.arm == "truestar":
        from truestar.compiler.dynamic import compile_dynamic
        dp = compile_dynamic(net.cpu(), (xs[1].cpu(),), axes=[{2: "H", 3: "W"}], dims={"H": (32, 256), "W": (32, 256)},
                             device=dev)
        net.to(dev)
        compiles = dp.stats.compiles

        def fn(x):
            return dp([x])[0]
    elif a.arm == "eager":
        def fn(x):
            with torch.no_grad():
                return net(x)
    else:
        import torch._dynamo
        from torch._dynamo.utils import counters
        torch._dynamo.config.cache_size_limit = 64
        cm = torch.compile(net, dynamic=True) if a.arm == "dynamic" else torch.compile(net)

        def fn(x):
            if a.arm == "mark":
                torch._dynamo.mark_dynamic(x, 2)
                torch._dynamo.mark_dynamic(x, 3)
            with torch.no_grad():
                return cm(x)
    firsts = []
    for x in xs:
        t0 = time.perf_counter()
        fn(x)
        _sync(dev)
        firsts.append(time.perf_counter() - t0)
        print(f"first {tuple(x.shape)} {firsts[-1]:.3f}s", file=sys.stderr, flush=True)
    to_first = time.perf_counter() - t_phase
    if a.arm in ("dynamic", "mark"):
        compiles = int(counters["stats"]["unique_graphs"])
        recompiles = sum(counters["recompiles"].values()) if "recompiles" in counters else None
    else:
        recompiles = 0
    steady = {}
    t_timed = time.perf_counter()
    for x in xs:
        ts = []
        for _ in range(a.steps):
            _sync(dev)
            t0 = time.perf_counter()
            fn(x)
            _sync(dev)
            ts.append(time.perf_counter() - t0)
        steady[f"{x.shape[2]}x{x.shape[3]}"] = statistics.median(ts) * 1e3
    print(json.dumps({"arm": a.arm, "device": dev, "batch": a.batch, "compiles": compiles, "recompiles": recompiles,
                      "to_all_first_s": round(to_first, 2), "timed_phase_s": round(time.perf_counter() - t_timed, 1),
                      "first_s": [round(f, 3) for f in firsts], "steady_ms": steady}), flush=True)


def report(paths):
    rows = {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            if line.startswith("{"):
                r = json.loads(line)
                rows[r["arm"]] = r
    ts = rows.get("truestar")
    print("| arm | compiles | to all first results (s) | steady median over sizes (ms) | best torch / truestar step |")
    print("|---|---|---|---|---|")
    for arm, r in rows.items():
        med = statistics.median(r["steady_ms"].values())
        ratio = ""
        if ts and arm != "truestar":
            ratio = statistics.median([r["steady_ms"][k] / ts["steady_ms"][k] for k in ts["steady_ms"]])
            ratio = f"{ratio:.2f}"
        print(f"| {arm} | {r['compiles']} | {r['to_all_first_s']} | {med:.3f} | {ratio} |")


if __name__ == "__main__":
    main()
