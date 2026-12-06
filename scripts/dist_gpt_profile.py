"""One GPU profile of the native_dp_bench GPT step: Truestar's compiled step against torch eager (the
arm DDP runs per replica), the same model, data and optimizer. Prints step ms, the first call and steady
peak memory apart, and the GPU kernel time per category and per kernel name (torch.profiler, CUPTI).

    PYTHONPATH=src python scripts/dist_gpt_profile.py --depth 4 --batch 2 --sides ts,torch [--json out.json]

The first call peak and the steady peak are separate numbers: native_dp_bench's peak_mb spans both.
"""
import argparse
import importlib.util
import json
import os
import statistics
import sys
import time


def _bench():
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("native_dp_bench", os.path.join(here, "native_dp_bench.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["native_dp_bench"] = m     # truestar.native reads its functions' module globals
    spec.loader.exec_module(m)
    return m


CATS = (("gemm", ("gemm", "sgemm", "matmul", "_mm", "linear", "lumen", "cutlass", "dot")),
        ("attention", ("attn", "attention", "fmha", "flash", "sdpa", "softmax_bwd")),
        ("loss", ("cross_entropy", "nll", "log_softmax", "logsumexp", "_ce")),
        ("optimizer", ("adam", "multi_tensor", "foreach", "update")),
        ("norm", ("layer_norm", "layernorm", "norm")),
        ("copy", ("copy", "memcpy", "memset", "fill", "cat")))


def category(name):
    n = name.lower()
    for cat, keys in CATS:
        if any(k in n for k in keys):
            return cat
    return "other"


def profile_steps(run, steps):
    import torch
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            run()
        torch.cuda.synchronize()
    per = {}
    for ev in prof.events():
        if ev.device_type != torch.autograd.DeviceType.CUDA:
            continue
        d = per.setdefault(ev.name, [0.0, 0])
        d[0] += ev.device_time_total if hasattr(ev, "device_time_total") else ev.cuda_time_total
        d[1] += 1
    return {k: (v[0] / steps / 1000.0, v[1] / steps) for k, v in per.items()}   # ms and launches per step


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--vocab", type=int, default=50304)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--prof-steps", type=int, default=3)
    ap.add_argument("--sides", default="ts,torch")
    ap.add_argument("--top", type=int, default=14)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    a.model = "gpt"
    B = _bench()
    B._det()
    import torch

    dev = torch.device("cuda", 0)
    data = [tuple(t.to(dev) for t in b) for b in B.batches(a, 4)]
    out = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "args": vars(a),
           "verify": os.environ.get("TRUESTAR_VERIFY", "first"), "sides": {}}
    for side in a.sides.split(","):
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        print(f"  [{side}] build", flush=True)
        arm = B.TsArm(a, dev, None, None, True, whole=True) if side == "ts" else B.TorchArm(a, dev, "single")
        build_mb = (torch.cuda.max_memory_allocated(dev) - base) / 2**20
        print(f"  [{side}] first call", flush=True)
        arm(data[0])
        torch.cuda.synchronize()
        first_s = time.perf_counter() - t0
        first_mb = (torch.cuda.max_memory_allocated(dev) - base) / 2**20
        print(f"  [{side}] warm calls", flush=True)
        for b in data[1:3]:
            arm(b)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(dev)
        tt = []
        for i in range(a.reps):
            t = time.perf_counter()
            arm(data[i % len(data)])
            torch.cuda.synchronize()
            tt.append((time.perf_counter() - t) * 1000)
        steady_mb = (torch.cuda.max_memory_allocated(dev) - base) / 2**20
        held_mb = (torch.cuda.memory_allocated(dev) - base) / 2**20
        k = [0]

        def run():
            arm(data[k[0] % len(data)])
            k[0] += 1
        if side == "ts":     # the compiled step's own memory plan: peak, resident, the largest values live there
            for cp in getattr(arm.step.executor, "programs", None) or []:
                try:
                    plan = cp.memory_plan({"B": a.batch, "T": a.ctx})
                except Exception as exc:  # noqa: BLE001 - diagnostics only
                    print(f"  plan: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                    continue
                print(f"  plan: resident {plan.resident_bytes / 2**20:.0f} MB peak {plan.peak_bytes / 2**20:.0f} MB "
                      f"hold {plan.hold_peak_bytes / 2**20:.0f} MB at {str(plan.peak_step)[:160]}", flush=True)
                for v in sorted(plan.live_at_peak, key=lambda d: -d.get("bytes", 0))[:12]:
                    print(f"    {v.get('bytes', 0) / 2**20:8.1f} MB {str({k: v[k] for k in v if k != 'bytes'})[:150]}",
                          flush=True)
        per = profile_steps(run, a.prof_steps)
        cats = {}
        for name, (ms, n) in per.items():
            c = cats.setdefault(category(name), [0.0, 0.0])
            c[0] += ms
            c[1] += n
        row = {"ms": statistics.median(tt), "min_ms": min(tt), "first_call_s": first_s, "build_mb": build_mb,
               "first_peak_mb": first_mb, "steady_peak_mb": steady_mb, "held_mb": held_mb,
               "kernel_ms": sum(v[0] for v in per.values()), "launches": sum(v[1] for v in per.values()),
               "categories": {c: [round(v[0], 3), round(v[1], 1)] for c, v in sorted(cats.items(), key=lambda x: -x[1][0])},
               "top": [[n[:90], round(ms, 3), round(c, 1)] for n, (ms, c) in
                       sorted(per.items(), key=lambda x: -x[1][0])[:a.top]]}
        out["sides"][side] = row
        print(f"SIDE {side}: step {row['ms']:.1f} ms (min {row['min_ms']:.1f}), kernels {row['kernel_ms']:.1f} ms in "
              f"{row['launches']:.0f} launches; first call {first_s:.1f} s; MB build {build_mb:.0f} first peak "
              f"{first_mb:.0f} steady peak {steady_mb:.0f} held {held_mb:.0f}", flush=True)
        print("  cats " + "; ".join(f"{c} {v[0]:.1f} ms/{v[1]:.0f}" for c, v in row["categories"].items()), flush=True)
        for n, ms, c in row["top"]:
            print(f"  {ms:8.2f} ms {c:5.0f}x {n}", flush=True)
        del arm
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    main()
