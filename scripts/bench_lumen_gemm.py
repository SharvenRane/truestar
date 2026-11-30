"""Lumen E2 GEMM against cuBLAS (torch.matmul), torch.compile(mode="max-autotune") and an
autotuned Triton matmul, on one GPU in one process.

Method (benchmark rules of the gap wave): every implementation is warmed up about 0.5 s before
its first round and 0.1 s before every timed round; rounds are interleaved in a shuffled order;
each round times a loop of launches with CUDA events (at least 10 ms); medians and the spread
(min, max) of ROUNDS rounds are reported, with TFLOPS, GB/s and a roofline line. Each result is
checked against the float64 product (relative Frobenius error), Lumen's output for bitwise
identity across two runs and across every schedule it tried (all schedules share one declared
order), and against the CPU spec emulator on a corner block.

usage: python scripts/bench_lumen_gemm.py [--quick] [--rounds 25] [--only square|llm|decode]
           [--precision half|fp32|tf32|all]
Prints one line "RESULT {json}" per case.

--precision fp32 adds the strict float32 rows (Lumen's FMA chain SGEMM against cuBLAS SGEMM, a
Triton tl.dot with input_precision="ieee" and torch.compile max-autotune, all with TF32 off);
--precision tf32 the TF32 rows (Lumen's mma.sync tf32 GEMM against the same three with TF32 on).
The "mlp" cases run the fused form relu(x @ w.T + bias) as one Lumen kernel against addmm + relu.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import triton
import triton.language as tl

from truestar.lumen import driver, gemm, gemm_f32 as g32
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import truestar_bench_stop as ST  # noqa: E402

LAST_STOP = {}

# ---------------------------------------------------------------------------- Triton baseline

_TCFG = [triton.Config({"BM": bm, "BN": bn, "BK": bk, "GM": 8}, num_warps=w, num_stages=s)
         for bm, bn, bk, w, s in [(128, 256, 64, 8, 3), (256, 128, 64, 8, 3), (128, 128, 64, 4, 4),
                                  (128, 128, 32, 4, 4), (128, 64, 32, 4, 4), (64, 128, 32, 4, 4),
                                  (64, 64, 64, 4, 4), (32, 64, 64, 4, 5), (16, 64, 128, 4, 5),
                                  (16, 128, 64, 4, 4), (16, 32, 128, 2, 6)]]


@triton.autotune(configs=_TCFG, key=["M", "N", "K", "sbk", "sbn", "PREC"])
@triton.jit
def _tri_mm(a, b, c, M, N, K, sam, sak, sbk, sbn, scm, scn, PREC: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr):
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(N, BN)
    width = GM * npn
    gid = pid // width
    first = gid * GM
    gsz = tl.minimum(npm - first, GM)
    pm = first + (pid % width) % gsz
    pn = (pid % width) // gsz
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    pa = a + rm[:, None] * sam + rk[None, :] * sak
    pb = b + rk[:, None] * sbk + rn[None, :] * sbn
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        left = K - k * BK
        x = tl.load(pa, mask=(rm[:, None] < M) & (rk[None, :] < left), other=0.0)
        y = tl.load(pb, mask=(rk[:, None] < left) & (rn[None, :] < N), other=0.0)
        acc = tl.dot(x, y, acc, input_precision=PREC)
        pa += BK * sak
        pb += BK * sbk
    tl.store(c + rm[:, None] * scm + rn[None, :] * scn, acc.to(c.dtype.element_ty),
             mask=(rm[:, None] < M) & (rn[None, :] < N))


def triton_mm(a, b_kn_view, out, prec="ieee"):
    """prec: how float32 operands multiply ("ieee": FMA units, "tf32": tensor cores); half
    precision operands ignore it."""
    M, K = a.shape
    N = b_kn_view.shape[1]
    grid = lambda m: (triton.cdiv(M, m["BM"]) * triton.cdiv(N, m["BN"]),)
    _tri_mm[grid](a, b_kn_view, out, M, N, K, a.stride(0), a.stride(1), b_kn_view.stride(0),
                  b_kn_view.stride(1), out.stride(0), out.stride(1), prec)
    return out


# ---------------------------------------------------------------------------- timing

def _loop(fn, n):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e) / n * 1e3     # us


def _warm(fn, seconds):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        fn()
    torch.cuda.synchronize()


def _reps(fn):
    t = _loop(fn, 3)
    return max(3, int(10_000 / max(t, 1.0)))


def measure(fns, rounds):
    reps = {}
    for name, fn in fns.items():
        _warm(fn, 0.5)
        reps[name] = _reps(fn)
    # rounds through truestar_bench_stop: Lumen vs every baseline, stops early only when decisive
    row = ST.Row(list(fns), truestar=[n for n in fns if n == "lumen"], max_rounds=rounds, label="gemm")
    for order in row.rounds(seed=random.randrange(1 << 30)):
        got = {}
        for n in order:
            _warm(fns[n], 0.1)
            got[n] = [_loop(fns[n], reps[n])]
        row.add_round(got)
    times = row.samples()
    LAST_STOP.clear()
    LAST_STOP.update(row.result())
    return {n: {"median_us": float(np.median(v)), "min_us": float(np.min(v)),
                "max_us": float(np.max(v)), "rounds": len(v)} for n, v in times.items()}


LUMEN_CANDIDATES = [
    gemm.GemmConfig(128, 128, 32, 2, 2, 4), gemm.GemmConfig(128, 128, 32, 2, 2, 3),
    gemm.GemmConfig(128, 128, 64, 2, 2, 3), gemm.GemmConfig(128, 256, 32, 2, 4, 3),
    gemm.GemmConfig(256, 128, 32, 4, 2, 3), gemm.GemmConfig(128, 128, 32, 2, 4, 4),
    gemm.GemmConfig(64, 128, 32, 2, 2, 4), gemm.GemmConfig(128, 64, 32, 2, 2, 4),
    gemm.GemmConfig(64, 64, 64, 2, 2, 4), gemm.GemmConfig(32, 64, 64, 1, 2, 6),
    gemm.GemmConfig(16, 64, 64, 1, 2, 6), gemm.GemmConfig(16, 32, 128, 1, 2, 6),
    gemm.GemmConfig(16, 128, 64, 1, 4, 4), gemm.GemmConfig(32, 128, 64, 1, 4, 4),
    gemm.GemmConfig(64, 256, 32, 2, 4, 3),
]


def lumen_tune(a, b, bl, out):
    M = a.shape[0]
    cands = [c for c in LUMEN_CANDIDATES if c.BM <= max(16, 4 * M) or M >= 128]
    best, bits, tried = None, None, []
    for cfg in cands:
        try:
            gemm.matmul(a, b, b_layout=bl, config=cfg, out=out)
        except Exception as e:      # resource limits on this chip: not a candidate
            tried.append((str(cfg), f"skip: {type(e).__name__}"))
            continue
        torch.cuda.synchronize()
        bv = out.view(torch.int16).clone()
        if bits is None:
            bits = bv
        elif not torch.equal(bits, bv):
            raise SystemExit(f"Lumen schedules disagree bitwise: {cfg}")
        fn = lambda cfg=cfg: gemm.matmul(a, b, b_layout=bl, config=cfg, out=out)
        _warm(fn, 0.05)
        t = min(_loop(fn, max(3, _reps(fn) // 3)) for _ in range(3))
        tried.append((str(cfg), round(t, 2)))
        if best is None or t < best[1]:
            best = (cfg, t)
    return best[0], tried, bits


def case(kind, M, N, K, dt, bl, rounds, peak_tflops, peak_gbs, compile_mode=True):
    tdt = {"float16": torch.float16, "bfloat16": torch.bfloat16}[dt]
    g = torch.Generator(device="cuda").manual_seed(M * 7 + N * 3 + K)
    a = torch.randn(M, K, device="cuda", generator=g).to(tdt)
    if bl == "kn":
        b = torch.randn(K, N, device="cuda", generator=g).to(tdt)
        bkn = b
    else:
        b = torch.randn(N, K, device="cuda", generator=g).to(tdt)
        bkn = b.t()
    outs = {n: torch.empty(M, N, device="cuda", dtype=tdt) for n in ("lumen", "triton")}
    phase = {}                           # wall seconds per phase: where a case's GPU lock time goes
    tp = time.perf_counter()
    cfg, tried, lbits = lumen_tune(a, b, bl, outs["lumen"])
    phase["lumen_tune_s"] = round(time.perf_counter() - tp, 2)
    fns = {
        "cublas": lambda: torch.matmul(a, bkn),
        "lumen": lambda: gemm.matmul(a, b, b_layout=bl, config=cfg, out=outs["lumen"]),
        "triton": lambda: triton_mm(a, bkn, outs["triton"]),
    }
    if compile_mode:
        cf = torch.compile(lambda x, y: torch.matmul(x, y), mode="max-autotune", dynamic=False)
        t0 = time.perf_counter()
        cf(a, bkn)
        torch.cuda.synchronize()
        fns["compile_max_autotune"] = lambda: cf(a, bkn)
        ctime = time.perf_counter() - t0
    tp = time.perf_counter()
    triton_mm(a, bkn, outs["triton"])   # Triton's autotune on its first call, outside the timed rounds
    torch.cuda.synchronize()
    phase["triton_autotune_s"] = round(time.perf_counter() - tp, 2)
    tp = time.perf_counter()
    res = measure(fns, rounds)
    phase["timed_rounds_s"] = round(time.perf_counter() - tp, 2)
    tp = time.perf_counter()
    # verification against float64
    exact = a.double() @ bkn.double()
    nrm = exact.norm().item()
    vals = {"cublas": torch.matmul(a, bkn), "lumen": gemm.matmul(a, b, b_layout=bl, config=cfg),
            "triton": triton_mm(a, bkn, torch.empty(M, N, device="cuda", dtype=tdt))}
    if compile_mode:
        vals["compile_max_autotune"] = fns["compile_max_autotune"]()
    for n, v in vals.items():
        res[n]["rel_err_f64"] = ((v.double() - exact).norm().item() / nrm) if nrm else 0.0
    again = gemm.matmul(a, b, b_layout=bl, config=cfg)
    bitwise_runs = bool(torch.equal(again.view(torch.int16), vals["lumen"].view(torch.int16)))
    bitwise_cfgs = bool(torch.equal(lbits, vals["lumen"].view(torch.int16)))
    # spec emulator on a corner block (all K)
    mb, nb = min(M, 16), min(N, 16)
    arch = driver.arch(0)
    sp = gemm.spec(a[:mb].float().cpu().numpy(), bkn[:, :nb].float().cpu().numpy(), arch, dt)
    spec_ok = bool(np.array_equal(
        torch.from_numpy(sp).to(tdt).view(torch.int16).numpy(),
        vals["lumen"][:mb, :nb].contiguous().cpu().view(torch.int16).numpy()))
    phase["verify_s"] = round(time.perf_counter() - tp, 2)
    flops = 2.0 * M * N * K
    byts = 2.0 * (M * K + K * N + M * N)
    for n in res:
        t = res[n]["median_us"] * 1e-6
        res[n]["tflops"] = flops / t / 1e12
        res[n]["gbs"] = byts / t / 1e9
        res[n]["roofline_frac"] = max(flops / t / 1e12 / peak_tflops, byts / t / 1e9 / peak_gbs)
    best_base = min(("cublas", "triton", "compile_max_autotune"),
                    key=lambda n: res[n]["median_us"] if n in res else 1e18)
    out = {"kind": kind, "M": M, "N": N, "K": K, "dtype": dt, "b_layout": bl,
           "gpu": torch.cuda.get_device_name(0), "arch": arch, "lumen_config": str(cfg),
           "lumen_tried": tried, "bitwise_runs": bitwise_runs, "bitwise_all_schedules": bitwise_cfgs,
           "spec_bitwise_corner": spec_ok, "results": res,
           "speed_vs_cublas": res["cublas"]["median_us"] / res["lumen"]["median_us"],
           "speed_vs_triton": res["triton"]["median_us"] / res["lumen"]["median_us"],
           "best_baseline": best_base,
           "speed_vs_best": res[best_base]["median_us"] / res["lumen"]["median_us"]}
    if compile_mode:
        out["speed_vs_compile"] = res["compile_max_autotune"]["median_us"] / res["lumen"]["median_us"]
        out["compile_s"] = ctime
    # compact line (the Modal runner keeps only the last 20 KB of stdout)
    short = dict(out)
    out["stop"] = dict(LAST_STOP)
    out["phase_s"] = phase
    short["lumen_tried"] = sorted([t for t in tried if not isinstance(t[1], str)],
                                  key=lambda t: t[1])[:3]
    short["results"] = {n: {"med": round(r["median_us"], 2), "min": round(r["min_us"], 2),
                            "max": round(r["max_us"], 2), "n": r["rounds"],
                            "err": float(f"{r['rel_err_f64']:.4g}"), "tf": round(r["tflops"], 2),
                            "roof": round(r["roofline_frac"], 3)} for n, r in res.items()}
    for k_ in list(short):
        if isinstance(short[k_], float):
            short[k_] = round(short[k_], 3)
    print("RESULT " + json.dumps(short, separators=(",", ":")), flush=True)
    return out


# ---------------------------------------------------------------------------- float32 rows

F32_CANDIDATES = {
    "fma": [g32.SgemmConfig(128, 128, 16, 8, 8, 2), g32.SgemmConfig(128, 128, 16, 8, 8, 3),
            g32.SgemmConfig(64, 256, 16, 8, 8, 2), g32.SgemmConfig(256, 64, 16, 8, 8, 2),
            g32.SgemmConfig(128, 256, 16, 8, 8, 2), g32.SgemmConfig(256, 128, 16, 8, 8, 2),
            g32.SgemmConfig(128, 128, 16, 4, 8, 2), g32.SgemmConfig(128, 128, 16, 8, 4, 2),
            g32.SgemmConfig(64, 128, 32, 4, 8, 2), g32.SgemmConfig(64, 128, 16, 4, 8, 2),
            g32.SgemmConfig(64, 128, 16, 8, 8, 2), g32.SgemmConfig(64, 64, 16, 4, 4, 2),
            g32.SgemmConfig(32, 128, 32, 4, 8, 2), g32.SgemmConfig(16, 128, 32, 2, 8, 2),
            g32.SgemmConfig(16, 256, 32, 2, 8, 2), g32.SgemmConfig(16, 128, 32, 4, 4, 3)],
    "tf32": [gemm.GemmConfig(128, 128, 16, 2, 2, 4), gemm.GemmConfig(128, 128, 32, 2, 2, 3),
             gemm.GemmConfig(128, 256, 16, 2, 4, 3), gemm.GemmConfig(256, 128, 16, 4, 2, 3),
             gemm.GemmConfig(128, 128, 16, 2, 4, 4), gemm.GemmConfig(64, 128, 16, 2, 2, 4),
             gemm.GemmConfig(64, 128, 32, 2, 2, 3), gemm.GemmConfig(128, 64, 16, 2, 2, 4),
             gemm.GemmConfig(64, 64, 16, 2, 2, 4), gemm.GemmConfig(64, 64, 32, 2, 2, 4),
             gemm.GemmConfig(32, 64, 32, 1, 2, 4), gemm.GemmConfig(16, 64, 32, 1, 2, 4),
             gemm.GemmConfig(16, 64, 64, 1, 2, 4), gemm.GemmConfig(16, 128, 32, 1, 4, 4),
             gemm.GemmConfig(32, 128, 32, 1, 4, 4)],
}


def lumen_tune32(kind, run, out, M):
    """Fastest Lumen float32 schedule; every candidate must give the same bits (the declared
    order names none of them). run(cfg) launches into out."""
    cands = [c for c in F32_CANDIDATES[kind] if c.BM <= max(16, 4 * M) or M >= 128]
    best, bits, tried = None, None, []
    for cfg in cands:
        out.fill_(float("nan"))
        try:
            run(cfg)
        except Exception as e:      # an unsupported schedule or a resource limit on this chip
            tried.append((str(cfg), f"skip: {type(e).__name__}"))
            continue
        torch.cuda.synchronize()
        bv = out.view(torch.int32).clone()
        if bits is None:
            bits = bv
        elif not torch.equal(bits, bv):
            raise SystemExit(f"Lumen float32 schedules disagree bitwise: {cfg}")
        fn = lambda cfg=cfg: run(cfg)
        _warm(fn, 0.05)
        t = min(_loop(fn, max(3, _reps(fn) // 3)) for _ in range(3))
        tried.append((str(cfg), round(t, 2)))
        if best is None or t < best[1]:
            best = (cfg, t)
    return best[0], tried, bits


def case32(kind, M, N, K, prec, bl, rounds, peak_tflops, peak_gbs, compile_mode=True):
    """One float32 row. prec "fp32": strict IEEE on both sides (TF32 off); "tf32": TF32 on both
    sides. kind "mlp" runs relu(x @ w.T + bias): one fused Lumen kernel against addmm + relu."""
    from truestar import tolerance
    lk = "fma" if prec == "fp32" else "tf32"
    lp = "strict" if prec == "fp32" else "tf32"
    tprec = "ieee" if prec == "fp32" else "tf32"
    fused = kind == "mlp"
    torch.backends.cuda.matmul.allow_tf32 = prec == "tf32"
    torch.backends.cudnn.allow_tf32 = prec == "tf32"
    g = torch.Generator(device="cuda").manual_seed(M * 7 + N * 3 + K)
    a = torch.randn(M, K, device="cuda", generator=g)
    if bl == "kn":
        b = torch.randn(K, N, device="cuda", generator=g)
        bkn = b
    else:
        b = torch.randn(N, K, device="cuda", generator=g)
        bkn = b.t()
    bias = torch.randn(N, device="cuda", generator=g) if fused else None
    outs = {n: torch.empty(M, N, device="cuda") for n in ("lumen", "triton")}

    def lumen(cfg, out=None):
        return g32.matmul(a, b, b_layout=bl, precision=lp, bias=bias, relu=fused, config=cfg,
                          out=outs["lumen"] if out is None else out)

    def tri(out=None):
        o = triton_mm(a, bkn, outs["triton"] if out is None else out, tprec)
        return o.add_(bias).relu_() if fused else o

    def torch_ref(x, y, v=None):
        return torch.relu(torch.addmm(v, x, y)) if fused else torch.matmul(x, y)

    targs = (a, bkn, bias) if fused else (a, bkn)
    cfg, tried, lbits = lumen_tune32(lk, lumen, outs["lumen"], M)
    fns = {"cublas": lambda: torch_ref(*targs), "lumen": lambda: lumen(cfg), "triton": tri}
    if compile_mode:
        cf = torch.compile(torch_ref, mode="max-autotune", dynamic=False)
        t0 = time.perf_counter()
        cf(*targs)
        torch.cuda.synchronize()
        fns["compile_max_autotune"] = lambda: cf(*targs)
        ctime = time.perf_counter() - t0
    res = measure(fns, rounds)
    # verification: float64, Truestar's tolerance check under the row's policy, bits
    exact = a.double() @ bkn.double()
    if fused:
        exact = torch.relu(exact + bias.double())
    nrm = exact.norm().item()
    fresh = lambda: torch.full((M, N), float("nan"), device="cuda")   # noqa: E731
    vals = {"cublas": torch_ref(*targs), "lumen": lumen(cfg, fresh()), "triton": tri(fresh())}
    if compile_mode:
        vals["compile_max_autotune"] = fns["compile_max_autotune"]()
    for n, v in vals.items():
        res[n]["rel_err_f64"] = ((v.double() - exact).norm().item() / nrm) if nrm else 0.0
        res[n]["checker_ok"] = bool(tolerance.close_report(torch_ref, targs, v,
                                                           tf32=prec == "tf32").ok)
    again = lumen(cfg, fresh())
    bitwise_runs = bool(torch.equal(again.view(torch.int32), vals["lumen"].view(torch.int32)))
    bitwise_cfgs = bool(torch.equal(lbits, vals["lumen"].view(torch.int32)))
    mb, nb = min(M, 16), min(N, 16)
    arch = driver.arch(0)
    sp = g32.spec(a[:mb].cpu().numpy(), bkn[:, :nb].contiguous().cpu().numpy(), lk, arch,
                  bias=None if bias is None else bias[:nb].cpu().numpy(), relu=fused)
    spec_ok = bool(np.array_equal(
        sp.view(np.int32), vals["lumen"][:mb, :nb].contiguous().cpu().view(torch.int32).numpy()))
    flops = 2.0 * M * N * K
    byts = 4.0 * (M * K + K * N + M * N)
    for n in res:
        t = res[n]["median_us"] * 1e-6
        res[n]["tflops"] = flops / t / 1e12
        res[n]["gbs"] = byts / t / 1e9
        res[n]["roofline_frac"] = max(flops / t / 1e12 / peak_tflops, byts / t / 1e9 / peak_gbs)
    best_base = min(("cublas", "triton", "compile_max_autotune"),
                    key=lambda n: res[n]["median_us"] if n in res else 1e18)
    out = {"kind": kind, "M": M, "N": N, "K": K, "dtype": "float32", "precision": prec,
           "fused_epilogue": "relu(acc + bias[j])" if fused else "none", "b_layout": bl,
           "gpu": torch.cuda.get_device_name(0), "arch": arch, "lumen_config": str(cfg),
           "lumen_order": str(g32.ORDERS[lk]),
           "bitwise_runs": bitwise_runs, "bitwise_all_schedules": bitwise_cfgs,
           "spec_bitwise_corner": spec_ok, "stop": dict(LAST_STOP),
           "lumen_tried": sorted([t for t in tried if not isinstance(t[1], str)],
                                 key=lambda t: t[1])[:3],
           "results": {n: {"med": round(r["median_us"], 2), "min": round(r["min_us"], 2),
                           "max": round(r["max_us"], 2), "n": r["rounds"],
                           "err": float(f"{r['rel_err_f64']:.4g}"), "chk": r["checker_ok"],
                           "tf": round(r["tflops"], 2), "roof": round(r["roofline_frac"], 3)}
                       for n, r in res.items()},
           "speed_vs_cublas": round(res["cublas"]["median_us"] / res["lumen"]["median_us"], 3),
           "speed_vs_triton": round(res["triton"]["median_us"] / res["lumen"]["median_us"], 3),
           "best_baseline": best_base,
           "speed_vs_best": round(res[best_base]["median_us"] / res["lumen"]["median_us"], 3)}
    if compile_mode:
        out["speed_vs_compile"] = round(res["compile_max_autotune"]["median_us"]
                                        / res["lumen"]["median_us"], 3)
        out["compile_s"] = round(ctime, 1)
    print("RESULT " + json.dumps(out, separators=(",", ":")), flush=True)
    return out


def cases32(quick: bool):
    """(kind, M, N, K, layout) of the float32 rows; the second element says whether
    torch.compile max-autotune runs on it by default."""
    if quick:
        return [(("square", 1024, 1024, 1024, "kn"), False), (("mlp", 256, 1024, 1024, "nk"), False)]
    out = [(("square", s, s, s, "kn"), s in (1024, 4096)) for s in (512, 1024, 2048, 4096)]
    out += [(("mlp", 4096, 4096, 1024, "nk"), True), (("mlp", 4096, 1024, 4096, "nk"), False),
            (("mlp", 256, 4096, 4096, "nk"), True), (("mlp", 32, 4096, 4096, "nk"), False),
            (("llm", 4096, 11008, 4096, "nk"), True), (("llm", 4096, 4096, 11008, "nk"), False),
            (("decode", 1, 11008, 4096, "nk"), False), (("decode", 16, 11008, 4096, "nk"), True)]
    return out


# max-autotune takes about a minute or more per shape (Inductor benchmarks its Triton templates
# and cuBLAS); it runs on these representative cases unless --compile-all
COMPILE_SUBSET = {("square", 1024, 1024, 1024, "float16", "kn"),
                  ("square", 4096, 4096, 4096, "float16", "kn"),
                  ("llm", 4096, 11008, 4096, "float16", "nk"),
                  ("llm", 4096, 4096, 11008, "float16", "nk"),
                  ("decode", 1, 11008, 4096, "float16", "nk"),
                  ("decode", 16, 11008, 4096, "float16", "nk"),
                  ("decode", 64, 11008, 4096, "float16", "nk")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=25)
    ap.add_argument("--only", default="")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--compile-all", action="store_true",
                    help="torch.compile max-autotune on every case (default: the COMPILE_SUBSET)")
    ap.add_argument("--deadline", type=float, default=1800.0,
                    help="seconds after which no new case starts (results so far are printed)")
    ap.add_argument("--peak-tflops", type=float, default=121.0)   # L4 dense fp16/bf16 datasheet
    ap.add_argument("--peak-gbs", type=float, default=300.0)
    ap.add_argument("--precision", default="half", choices=["half", "fp32", "tf32", "all"],
                    help="half: the float16 / bfloat16 rows; fp32: strict float32 rows; tf32: "
                         "TF32 rows; all: every row")
    ap.add_argument("--peak-tflops-fp32", type=float, default=0.0,
                    help="FMA unit peak of the GPU for the strict float32 roofline (default: "
                         "--peak-tflops)")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    random.seed(0)
    cases = []
    sq = [512, 1024, 2048, 4096, 8192] if not args.quick else [1024]
    for s in sq:
        cases.append(("square", s, s, s, "float16", "kn"))
    for s in ([4096] if not args.quick else []):
        cases.append(("square", s, s, s, "bfloat16", "kn"))
    llm = [(4096, 11008, 4096), (4096, 4096, 11008)] if not args.quick else []
    for M, N, K in llm:
        cases.append(("llm", M, N, K, "float16", "nk"))
        cases.append(("llm", M, N, K, "bfloat16", "nk"))
    dec = [1, 16, 32, 64] if not args.quick else [16]
    for M in dec:
        cases.append(("decode", M, 11008, 4096, "float16", "nk"))
        cases.append(("decode", M, 4096, 11008, "float16", "nk"))
    t_start = time.perf_counter()
    if args.precision == "half":
        precs = []
    else:
        precs = ["fp32", "tf32"] if args.precision == "all" else [args.precision]
    for prec in precs:
        peak = args.peak_tflops_fp32 or args.peak_tflops if prec == "fp32" else args.peak_tflops
        for c, in_subset in cases32(args.quick):
            if args.only and c[0] != args.only:
                continue
            if time.perf_counter() - t_start > args.deadline:
                print("DEADLINE skip", prec, c, flush=True)
                continue
            use_compile = not args.no_compile and (args.compile_all or in_subset)
            try:
                case32(*c[:4], prec, c[4], args.rounds, peak, args.peak_gbs, use_compile)
            except SystemExit:
                raise
            except Exception as e:
                print("CASEFAIL", prec, c, type(e).__name__, str(e)[:500], flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.precision not in ("half", "all"):
        return
    for c in cases:
        if args.only and c[0] != args.only:
            continue
        if time.perf_counter() - t_start > args.deadline:
            print("DEADLINE skip", c, flush=True)
            continue
        use_compile = not args.no_compile and (args.compile_all or c in COMPILE_SUBSET)
        try:
            case(*c, args.rounds, args.peak_tflops, args.peak_gbs, use_compile)
        except SystemExit:
            raise
        except Exception as e:
            print("CASEFAIL", c, type(e).__name__, str(e)[:500], flush=True)


if __name__ == "__main__":
    main()
