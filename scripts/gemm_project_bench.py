"""Cost and fault injection study of the projection checks (docs/GEMM_VERIFY.md).

    PYTHONPATH=src python scripts/gemm_project_bench.py cost --m 1024 --k 4096 --n 4096
    PYTHONPATH=src python scripts/gemm_project_bench.py step
    PYTHONPATH=src python scripts/gemm_project_bench.py faults --trials 2000
    (cost and step take --device cuda)

Prints one JSON document. ``cost``: the prefilter, the later call check and the float64 reference
matmul of one linear, and the first call of a compiled linear program with the default checks and
with TRUESTAR_VERIFY=first+project. ``step``: a small MLP training step's first and later calls in
both modes. ``faults``: injected faults against the observed and the predicted miss rates.
Dev numbers only (a CPU, not the ranking machine).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time

import torch


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _best(fn, rounds=5):
    ts = []
    for _ in range(rounds):
        _sync()
        t = time.perf_counter()
        fn()
        _sync()
        ts.append(time.perf_counter() - t)
    return min(ts), sorted(ts)[len(ts) // 2]


def cost(args):
    from truestar.compiler import compile_program
    from truestar.ir.core import Builder
    from truestar.kernel import gemmproject as GP
    from truestar.kernel import verify as KV
    M, K, N = args.m, args.k, args.n
    dev = args.device
    g = torch.Generator().manual_seed(0)
    x = torch.randn(M, K, generator=g).to(dev)
    w = torch.randn(N, K, generator=g).to(dev)
    c = x @ w.T
    con = GP.contraction("linear", [x, w, None], c)
    tol = KV.BASE_TOL["float32"] * max(1.0, math.log2(K) / 4.0)
    out = {"shape": [M, K, N], "device": dev, "threads": torch.get_num_threads(), "rounds": args.rounds}
    out["float32_matmul_s"] = _best(lambda: x @ w.T, args.rounds)
    out["float64_reference_s"] = _best(lambda: x.double() @ w.double().T, args.rounds)
    verdicts = []
    out["prefilter_s"] = _best(lambda: verdicts.append(GP.prefilter(con, tol, KV.FLOOR_REDUCE)), args.rounds)
    out["prefilter_accepted"] = sum(v.accepted for v in verdicts)
    out["prefilter_ratio"] = max(v.ratio for v in verdicts)
    out["fault_check_s"] = _best(lambda: GP.fault_check(con, GP.UNIT[torch.float32]), args.rounds)
    # the compiled executor: one linear program, first call per process of a fresh compile
    b = Builder("lin")
    xi = b.input("x", torch.float32, (M, K))
    wi = b.input("w", torch.float32, (N, K))
    prog = b.build([b.op("linear", xi, wi, None)])
    from truestar import kernel as K
    for mode in (None, "project"):
        firsts, verifies = [], []
        for _ in range(args.rounds):
            K.compiler.clear_memory_cache()      # each round is a first call of a new process
            cp = compile_program(prog, dev, "float32", verify=mode)
            _sync()
            t = time.perf_counter()
            cp([x, w])
            _sync()
            firsts.append(time.perf_counter() - t)
            verifies.append({"kernel": cp.kernel_verify_seconds, "region": cp.region_verify_seconds,
                             "end_to_end": cp.end_to_end_verify_seconds})
        later = _best(lambda: cp([x, w]), args.rounds)
        key = mode or "default"
        out[f"executor_{key}"] = {"first_call_s_min": min(firsts), "first_call_s_median": sorted(firsts)[len(firsts) // 2],
                                  "verify_parts_last": verifies[-1], "later_call_s": later,
                                  "projection": cp.projection if mode else None}
    return out


def _mlp_step(D, H, B, dev="cpu"):
    from torch.export import Dim
    from truestar import ir
    from truestar import train as T
    from truestar.ir.core import eval_dim, symbol
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(D, H), torch.nn.Tanh(), torch.nn.Linear(H, H), torch.nn.Tanh(),
                                torch.nn.Linear(H, D)).eval()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, D),), dynamic_shapes=({0: Dim("B", max=8192)},))
    step = T.build_train_step(prog, T.MSE(), T.SGD(1e-3, momentum=0.9), params=model)
    g = torch.Generator().manual_seed(1)
    vals = []
    for v in step.program.inputs:
        if v.name in step.initial:
            t = step.initial[v.name].clone()
        elif v.name == "lr":
            t = torch.tensor(1e-3, dtype=torch.float64)
        else:
            t = torch.randn(tuple(eval_dim(d, {symbol("B"): B}) for d in v.type.shape), generator=g)
        vals.append((t.float() if t.dtype.is_floating_point else t).to(dev))
    return step, vals


def step(args):
    from truestar.compiler import compile_program
    stp, vals = _mlp_step(args.d, args.h, args.b, args.device)
    out = {"mlp": [args.d, args.h, args.d], "batch": args.b, "device": args.device, "rounds": args.rounds}
    bits = {}
    from truestar import kernel as K
    for mode in (None, "project"):
        firsts, parts = [], None
        for _ in range(args.rounds):
            K.compiler.clear_memory_cache()      # each round is a first call of a new process
            cp = compile_program(stp.program, args.device, "float32", verify=mode)
            _sync()
            t = time.perf_counter()
            o = cp([v.clone() for v in vals])
            _sync()
            firsts.append(time.perf_counter() - t)
            parts = {"kernel": cp.kernel_verify_seconds, "region": cp.region_verify_seconds,
                     "end_to_end": cp.end_to_end_verify_seconds}
        bits[mode or "default"] = o
        later = _best(lambda: cp([v.clone() for v in vals]), args.rounds)
        out[mode or "default"] = {"first_call_s_min": min(firsts), "first_call_s_median": sorted(firsts)[len(firsts) // 2],
                                  "verify_parts_last": parts, "later_call_s": later,
                                  "projection": cp.projection if mode else None}
    out["same_bits"] = all(torch.equal(a, b) for a, b in zip(bits["default"], bits["project"]))
    return out


def _gauss_miss(err_row, mag_row, N, k):
    """The estimated miss of the later call check on one row with error ``err_row`` (exact
    per element errors) when the all ones probe does not see it: per block J the residual is normal
    with deviation ||err_J||, the bound about c_w E|g| sum_J mag; a miss needs every probe of every
    block under its bound."""
    from truestar.kernel import gemmproject as GP
    miss = 1.0
    for J in GP.blocks(N, GP.BLOCK):
        sigma = float(err_row[J].norm())
        T = math.sqrt(2 / math.pi) * float(mag_row[J].sum())
        p = 1.0 if sigma == 0 else math.erf(T / (sigma * math.sqrt(2)))
        miss *= p ** k
    return miss


def faults(args):
    """Each fault on a correct float32 output; observed miss rates against the math."""
    from truestar.kernel import gemmproject as GP
    from truestar.kernel import verify as KV
    M, K, N = args.m, args.k, args.n
    trials = args.trials
    res = {"shape": [M, K, N], "trials": trials}
    for data in ("gaussian", "nonnegative"):
        g = torch.Generator().manual_seed(2)
        if data == "gaussian":
            a, b = torch.randn(M, K, generator=g), torch.randn(K, N, generator=g)
        else:
            a, b = torch.rand(M, K, generator=g), torch.rand(K, N, generator=g)
        c = a @ b
        a64, b64 = a.double(), b.double()
        ref = a64 @ b64
        mag = a64.abs() @ b64.abs()
        tol = KV.BASE_TOL["float32"] * max(1.0, math.log2(K) / 4.0)
        cw = GP.correct_bound(K, GP.UNIT[torch.float32])
        rms = float(ref.pow(2).mean().sqrt())
        lo = min(KV.FLOOR_REDUCE * rms, float(ref.abs().max()))
        rows = {}
        gen = torch.Generator().manual_seed(3)

        def run(name, make, k_later, k_pre, miss_pre, predict_later, predict_pre):
            caught_l = caught_p = 0
            for t in range(trials):
                cf = make(gen)
                con = GP.contraction("matmul", [a, b], cf)
                if k_later:
                    v = GP.fault_check(con, GP.UNIT[torch.float32], k=k_later, seed=10_000 * t + 1)
                    caught_l += int(v.judged and not v.ok)
                if k_pre:
                    p = GP.prefilter(con, tol, KV.FLOOR_REDUCE, k=k_pre, miss=miss_pre, seed=10_000 * t + 2)
                    caught_p += int(not p.accepted)
            rows[name] = {"later_call_k": k_later, "later_observed_miss": 1 - caught_l / trials if k_later else None,
                          "later_predicted_miss": predict_later,
                          "prefilter_k": k_pre, "prefilter_miss_target": miss_pre,
                          "prefilter_observed_miss": 1 - caught_p / trials if k_pre else None,
                          "prefilter_bound": predict_pre}

        # 1. one wrong entry, delta sized against the later call bound of its block (k = 1 probe, so the
        # miss rate is observable): predicted miss per Gaussian probe erf(T / (delta sqrt 2)) with T the
        # bound's mean c_w E|g| sum over the block of (|A||B|)_ij, when the all ones probe cannot see it
        i, j = M // 3, N // 5
        J = next(s for s in GP.blocks(N, GP.BLOCK) if s.start <= j < s.stop)
        T = cw * math.sqrt(2 / math.pi) * float(mag[i, J].sum())
        T1 = cw * float(mag[i].sum())
        for f in (0.5, 1.0, 2.0):
            delta = f * T
            pred = math.erf(T / (delta * math.sqrt(2))) if delta < T1 else 0.0

            def one(gen, delta=delta):
                cf = c.clone()
                cf[i, j] += delta
                return cf
            run(f"one_entry_{f:g}T_later", one, 1, 0, None, pred, None)
        # the prefilter on one entry just over the bar: 1.01 tol max(|ref_ij|, lo); k = 1 and a target
        # of 1/4 so a miss is observable (the bound is 1/4 per contraction)
        den = max(abs(float(ref[i, j])), lo)

        def over_bar(gen):
            cf = c.clone()
            cf[i, j] += 1.01 * tol * den
            return cf
        run("one_entry_over_bar_prefilter", over_bar, 0, 1, 0.25, None, 0.25)
        # 2. a row scaled by 1 + 2**-10
        row = M // 2

        def scaled(gen):
            cf = c.clone()
            cf[row] *= 1 + 2.0 ** -10
            return cf
        resid1 = 2.0 ** -10 * abs(float(ref[row].sum()))
        lim1 = cw * float(mag[row].sum())
        run("row_scaled_1+2^-10", scaled, GP.PROBES, GP.PROBES, GP.MISS,
            0.0 if resid1 > 1.01 * lim1 else _gauss_miss(2.0 ** -10 * ref[row], cw * mag[row], N, GP.PROBES), GP.MISS)
        rows["row_scaled_1+2^-10"]["ones_probe_residual_over_bound"] = resid1 / lim1
        # 3. a whole wrong output: another matmul's result of the same size

        def wrong(gen):
            return torch.randn(M, K, generator=gen) @ b
        # the predicted miss of the worst row: an error of the size of the output on every element
        e_rows = (ref - (torch.randn(M, K, generator=torch.Generator().manual_seed(99)).double() @ b64))
        pred_w = max(_gauss_miss(e_rows[r], cw * mag[r], N, GP.PROBES) for r in range(0, M, max(1, M // 16)))
        run("whole_output_wrong", wrong, GP.PROBES, GP.PROBES, GP.MISS, pred_w, GP.MISS)
        res[data] = {"c_w": cw, "tol": tol, "rows": rows, "T_one_entry": T, "T_ones_probe": T1,
                     "bar_at_entry": tol * den}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("cost", "step", "faults"))
    ap.add_argument("--m", type=int, default=1024)
    ap.add_argument("--k", type=int, default=4096)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--h", type=int, default=2048)
    ap.add_argument("--b", type=int, default=1024)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--device", default="cpu", help="cost and step: where the program is compiled")
    args = ap.parse_args(argv)
    out = {"cost": cost, "step": step, "faults": faults}[args.what](args)
    json.dump(out, sys.stdout, indent=1, default=str)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
