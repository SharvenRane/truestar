"""Price of the 2026-11-28 owner decision: a new process verifies its first call against float64
even when the compile cache holds a record (docs/COMPILER.md, Verification, "What is verified, and
what is not").

    python D:/dev/truestar-research/tools/gpulock.py -- python scripts/bench_cache_recheck.py \\
        --before <src of the trusted record build> --after src --reps 20 --out results.json

For each case a cold process fills a cache directory of its own per source tree; then ``--reps``
rounds, each one new process per side, interleaved (the side that goes first alternates). Every
warm process is a restarted training run: other parameters and optimizer state than the record's
(a new checkpoint), the same shapes, called with ``update=`` (the restart path the record serves;
a donated CompiledTrainStep never used records). Timed in the child under the GPU lock with an idle,
warm GPU: compile_program, the first call (``first_ms``: the trusted record on ``before``, the
verification on ``after``) and a second call (``second_ms``). The outputs of the two sides at the
same round must be bitwise equal; ``after`` must have verified (end to end seconds > 0).

Cases: three toy training steps (tanh MLP d64 SGD, tanh MLP d256 AdamW, conv relu max pool SGD)
and the small Llama of scripts/bench_train_llama.py (preset ``small``: d256, 2 layers, vocab 1024,
seq 256, batch 2, AdamW), all float32 on CUDA.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = ("tanh_d64_sgd", "tanh_d256_adamw", "conv_relu_pool_sgd", "llama_small_adamw")


def build(case):
    import torch
    import torch.nn as nn
    from truestar import ir, train as T
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(1)
    if case.startswith("tanh"):
        d = 64 if "d64" in case else 256
        m = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 10)).eval()
        x = torch.randn(8, d, generator=g)
        y = torch.randint(0, 10, (8,), generator=g)
        loss = T.CrossEntropy()
    elif case.startswith("conv"):
        m = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                          nn.Linear(8 * 8 * 8, 10)).eval()
        x = torch.randn(4, 3, 16, 16, generator=g)
        y = torch.randint(0, 10, (4,), generator=g)
        loss = T.CrossEntropy()
    else:
        spec = importlib.util.spec_from_file_location("bench_train_llama", os.path.join(HERE, "bench_train_llama.py"))
        L = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(L)
        d, layers, heads, ffn, vocab, seq = L.PRESETS["small"]
        m = L.Llama(d, layers, heads, ffn, vocab, seq).eval()
        x = torch.randint(0, vocab, (2, seq), generator=g)
        y = x.clone()
        loss = T.CausalLM()
    opt = T.AdamW(1e-3) if "adamw" in case else T.SGD(0.05, momentum=0.9)
    st = T.build_train_step(ir.import_module(m, (x,), name=case), loss, opt, params=m)
    names = [v.name for v in st.program.inputs]

    def inputs(shift, dev):
        out = [x.clone().to(dev), y.clone().to(dev), torch.tensor(0.05 if "sgd" in case else 1e-3, device=dev)]
        for n in names[3:]:
            t = st.initial[n]
            out.append((t.to(torch.float32) + shift).to(dev) if t.is_floating_point() else t.clone().to(dev))
        return out
    upd = {3 + k: 3 + k for k in range(len(st.program.outputs) - 3)}
    return st.program, inputs, upd


def child(a):
    import torch
    sys.path.insert(0, HERE)
    import truestar_bench_lock as BL
    from truestar import compile_cache as CC
    from truestar.compiler import compile_program
    with BL.cpu_phase("build the step program", gpu=False):
        prog, inputs, upd = build(a.case)
    with BL.timed_region(f"first call {a.case}", warm=lambda: torch.ones(1 << 20, device="cuda").sum()):
        state = inputs(a.shift, "cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        cp = compile_program(prog, "cuda", "float32", accept_ill_conditioned=True)
        t1 = time.perf_counter()
        outs = cp(state, update=upd)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        digest = CC.tensor_digest(outs) + CC.tensor_digest(state)
        e2e = cp.end_to_end_verify_seconds
        cp(state, update=upd)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
    print("ROW " + json.dumps({"case": a.case, "compile_ms": (t1 - t0) * 1e3, "first_ms": (t2 - t1) * 1e3,
                               "second_ms": (t3 - t2) * 1e3, "verify": cp.compile_cache.get("verify"),
                               "e2e_s": e2e, "e2e_after_second_s": cp.end_to_end_verify_seconds,
                               "digest": hashlib.sha256(digest.encode()).hexdigest()[:16]}), flush=True)


def run_child(src, cache, case, shift):
    sys.path.insert(0, HERE)
    import truestar_bench_lock as BL
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.abspath(src), HERE]),
               TRUESTAR_CACHE_DIR=cache)
    env.setdefault("TRITON_CACHE_DIR", "E:/cache/triton")
    env.pop("TRUESTAR_COMPILE_CACHE", None)
    env.pop("TRUESTAR_VERIFY", None)
    cmd = [sys.executable, os.path.abspath(__file__), "--child", "--case", case, "--shift", str(shift)]
    with BL.hand_over(f"{case} child"):
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=3600)
    rows = [json.loads(l[4:]) for l in p.stdout.splitlines() if l.startswith("ROW ")]
    if p.returncode != 0 or not rows:
        raise RuntimeError(f"{case} child on {src} failed ({p.returncode}): {p.stderr[-3000:]}")
    return rows[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--case")
    ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--before")
    ap.add_argument("--after", default=os.path.join(os.path.dirname(HERE), "src"))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.child:
        return child(a)
    root = tempfile.mkdtemp(prefix="ts_cache_recheck_")
    sides = {"before": a.before, "after": a.after}
    result = {"argv": sys.argv, "cases": {}}
    for case in a.cases.split(","):
        caches = {s: os.path.join(root, f"{case}_{s}") for s in sides}
        cold = {s: run_child(src, caches[s], case, 0.0) for s, src in sides.items()}   # fills the cache
        rows = {s: [] for s in sides}
        for r in range(a.reps):
            order = list(sides) if r % 2 == 0 else list(sides)[::-1]
            for s in order:
                rows[s].append(run_child(sides[s], caches[s], case, 0.01 * (r + 1)))
        same = sum(b["digest"] == f["digest"] for b, f in zip(rows["before"], rows["after"]))
        med = {s: {k: statistics.median(x[k] for x in rows[s]) for k in ("compile_ms", "first_ms", "second_ms")}
               for s in sides}
        res = {"median": med, "extra_first_ms": med["after"]["first_ms"] - med["before"]["first_ms"],
               "verify": {s: sorted({x["verify"] for x in rows[s]}) for s in sides},
               "after_all_verified": all(x["e2e_s"] > 0 for x in rows["after"]),
               "after_second_not_verified": all(x["e2e_after_second_s"] == x["e2e_s"] for x in rows["after"]),
               "before_any_verified": any(x["e2e_s"] > 0 for x in rows["before"]),
               "bitwise_equal_rounds": f"{same}/{a.reps}", "cold": cold, "rows": rows}
        result["cases"][case] = res
        print(json.dumps({case: {k: v for k, v in res.items() if k not in ("rows", "cold")}}), flush=True)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
