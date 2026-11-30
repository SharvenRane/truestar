"""The llama bfloat16 AdamW step before and after two levers, against torch.compile max-autotune.

    GPULOCK_PRIO=0 PYTHONPATH=src python <tools>/gpulock.py -- python scripts/bench_train_levers.py

Sides, all in one process, each replayed from one CUDA graph: ``before`` (update kernels of their
own, the forward casts its weights), ``wgrad`` (the update in the weight gradient's epilogue),
``copies`` (that, and the step carries the 16 bit weight copies the update writes, the default), and
``autotune`` (bench_train_amp.torch_step). Every Truestar row says whether the fpstrict stage hook
(truestar/fpstrict.py) was installed; the fused update is on only with it. All sides use the ptxas
Triton bundles.
Every Truestar side runs its verified first call against float64; then all carried values of every
side are compared bit for bit with ``before`` after the same steps. A side that is refused or
differs is reported and not timed. Rounds visit the sides in a shuffled order, with about half a
second of warm up before each side's timed steps.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_train_amp as B  # noqa: E402

LEVERS = {"before": ("0", False), "wgrad": ("1", False), "copies": ("1", True)}


def emit(row, path):
    line = json.dumps(row)
    print(line, flush=True)
    if path:
        with open(path, "a") as f:     # kept apart from the log, which the baseline's autotuner floods
            print(line, file=f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--check-steps", type=int, default=6)
    ap.add_argument("--out", default="", help="also append every row to this file")
    ap.add_argument("--sides", default=",".join(LEVERS), help="Truestar sides to run, of " + ",".join(LEVERS))
    a = ap.parse_args()
    from truestar import fpstrict
    # every side compiles with the fpstrict hook (the package's deferred install can miss: a
    # find_spec("triton") before the import), else "before" and "wgrad" differ in rounding everywhere
    assert fpstrict.install(), "this Triton has no stage hook: the fused update is off"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(0)
    model, ex, data, tloss, loss_fn = B.make_case("llama", None)
    g = torch.Generator().manual_seed(1)
    batches = [tuple(t.cuda() for t in data(g)) for _ in range(4)]
    sides, ref, info = {}, None, {}
    os.environ["TRUESTAR_PDL"] = "0"
    for name, (wgrad, copies) in ((k, LEVERS[k]) for k in a.sides.split(",")):
        os.environ["TRUESTAR_WGRAD_UPDATE"] = wgrad
        try:
            ts = B.TruestarStep(model, ex, tloss, torch.bfloat16, graph=True, opt="adamw", weight_copies=copies)
            for k in range(a.check_steps):
                ts(*batches[k % len(batches)])
            torch.cuda.synchronize()
            state = {n: t.detach().clone() for n, t in ts.cs.carried_state().items()}
        except Exception as e:  # noqa: BLE001 (a refused side is a row)
            emit({"side": name, "failed": f"{type(e).__name__}: {str(e)[:500]}"}, a.out)
            continue
        ref = ref or state
        bad = [n for n in ref if not torch.equal(ref[n].reshape(-1).view(torch.uint8),
                                                 state[n].reshape(-1).view(torch.uint8))]
        fused = sum(1 for _, s in ts.cs.cp.plan.all_steps()
                    if getattr(getattr(getattr(s, "ck", None), "kernel", None), "wgrad_update", False))
        info[name] = {"kernels": ts.cs.cp.num_kernels, "fused_updates": fused, "same_bits_as_before": not bad,
                      "fpstrict": fpstrict.installed()}
        emit({"side": name, **info[name], "copied_back": ts.cs.copied_back, "differ": bad[:4]}, a.out)
        if not bad:
            sides[name] = ts
    os.environ["TRUESTAR_WGRAD_UPDATE"] = "1"
    f, _ = B.torch_step(model, loss_fn, torch.bfloat16, "max-autotune", opt_kind="adamw")
    for _ in range(5):
        f(*batches[0])
    sides["autotune"] = f
    x, y = batches[0]
    times = {k: [] for k in sides}
    order, rng = list(sides), random.Random(0)
    for _ in range(a.rounds):
        rng.shuffle(order)
        for k in order:
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 0.5:
                sides[k](x, y)
                torch.cuda.synchronize()
            for q, t in B.time_sides({k: sides[k]}, x, y, 1, a.reps).items():
                times[q] += t
    base = statistics.median(times["autotune"])
    for k, t in times.items():
        s = sorted(t)
        emit({"side": k, "median_ms": round(statistics.median(t), 3), "min_ms": round(s[0], 3),
                          "p10_ms": round(s[len(s) // 10], 3), "p90_ms": round(s[(9 * len(s)) // 10], 3),
                          "n": len(t), "autotune_over_side": round(base / statistics.median(t), 3), **info.get(k, {})}, a.out)


if __name__ == "__main__":
    main()
