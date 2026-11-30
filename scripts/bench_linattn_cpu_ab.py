"""CPU linear attention: the batched chunk form against the plain per chunk loop, interleaved.

For each family of ``truestar.testing_hf.LOWERED_2026`` the test model is imported and compiled for
the CPU in float32 (the setting of docs/LINEAR_ATTENTION.md section 10), then timed in interleaved
rounds: eager transformers, the compiled program with the plain per chunk loop
(``truestar.linattn.chunked._loop`` forced) and the compiled program as shipped (the batched form
after its first call bitwise comparison). Interleaving keeps a busy shared CPU from favouring one
arm. The two compiled arms must give the same bits; the script says whether they did.

    python scripts/bench_linattn_cpu_ab.py --families mamba2,qwen3_5 --rounds 15 --out results/linattn_import/cpu_ab.json
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import time

import torch

from truestar import ir
from truestar import testing_hf as th
import importlib

CH = importlib.import_module("truestar.linattn.chunked")


def _time(f, reps):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return min(ts)


def run(name, seq, batch, rounds, reps):
    from truestar.compiler import compile_program
    torch.manual_seed(0)
    model, _ = th.build(name, batch=batch)
    ids = torch.randint(3, th.VOCAB, (batch, seq), generator=torch.Generator().manual_seed(1))
    prog = ir.import_module(copy.deepcopy(model).double(), (ids,))
    cp = compile_program(prog, "cpu", "float32")
    batched = CH._batched
    with torch.no_grad():
        model(ids)
        out_new = cp([ids])[0]
        CH._batched = CH._loop
        try:
            out_old = cp([ids])[0]
        finally:
            CH._batched = batched
        arms = {"eager": [], "loop": [], "batched": []}
        for _ in range(rounds):
            arms["eager"].append(_time(lambda: model(ids), reps))
            CH._batched = CH._loop
            try:
                arms["loop"].append(_time(lambda: cp([ids]), reps))
            finally:
                CH._batched = batched
            arms["batched"].append(_time(lambda: cp([ids]), reps))
    res = {k + "_ms": 1e3 * statistics.median(v) for k, v in arms.items()}
    res.update(seq=seq, batch=batch, rounds=rounds, reps_per_round=reps, threads=torch.get_num_threads(),
               bitwise_equal=bool(torch.equal(out_new, out_old)),
               speedup_vs_loop=res["loop_ms"] / res["batched_ms"], speedup_vs_eager=res["eager_ms"] / res["batched_ms"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default=",".join(th.LOWERED_2026))
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = {"torch": torch.__version__}
    for name in a.families.split(","):
        out[name] = run(name, a.seq, a.batch, a.rounds, a.reps)
        print(name, json.dumps(out[name]), flush=True)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
