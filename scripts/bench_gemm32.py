"""Lumen's strict float32 GEMM against cuBLAS float32 (TF32 off) on the shapes the library slot
gets (the removed TRUESTAR_LIBRARY sent them to cuBLAS): the float32 MLP forward (the fair bench
MLP 1024-4096-4096-1024 GELU tanh, batch 512) and the small Llama training step of
scripts/bench_train_llama.py (batch 8), plus a square sweep. cuBLAS is called here as the
baseline only.

    PYTHONPATH=src python scripts/bench_gemm32.py --mode tune  [--only mlp,llama,square]
    PYTHONPATH=src python scripts/bench_gemm32.py --mode gate  [--json out.json]

Shapes. ``--probe`` (default on) runs the two rows' programs once and records every library slot
call (rows, N, K, the layout of each factor, the epilogue), so the shape
list is the one the programs really make; the built in list below is the fallback.

Sides, per shape, with the operands laid out as the library call has them:

* ``cublas``: the torch call kernel/library.py makes (mm, addmm(bias), _addmm_activation for
  GELU), float32, TF32 off (``torch.set_float32_matmul_precision("highest")``).
* ``truestar``: ``lumen.matmul`` (strict, the declared FMA chain) with the default schedule of
  ``gemm_f32.pick_config``; an A factor whose k axis is not contiguous is copied first (as the
  library route does), and the copy is timed.

``--mode tune`` times every schedule of ``gemm_f32.tune_space`` per shape (the fastest of 3
samples of at least 5 ms, CUDA events) and prints the best: schedules only, every one has the
same bits (checked: all outputs of a shape are compared bitwise). ``--mode gate`` times the
default schedule against cuBLAS, interleaved in shuffled rounds with the adaptive stopping rule
of truestar_bench_stop (ratio = cuBLAS time / Truestar time, above 1 Truestar is faster), 0.5 s
warm up before every sample. Each shape's Truestar output is checked against the float64
product (relative Frobenius error, next to cuBLAS's own) before any timing.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import truestar_bench_lock as BL  # noqa: E402
import truestar_bench_stop as ST  # noqa: E402
from truestar.lumen import gemm_f32 as g32  # noqa: E402
from truestar.lumen.errors import LumenError  # noqa: E402

# (name, M, N, K, a_t, b_layout, epi) fallback list; probe replaces the mlp and llama rows
FALLBACK = [
    ("mlp.fc1", 512, 4096, 1024, False, "nk", "gelu"),
    ("mlp.fc2", 512, 4096, 4096, False, "nk", "gelu"),
    ("mlp.fc3", 512, 1024, 4096, False, "nk", "bias"),
    # small Llama (d 256, ffn 704, 8 x 256 tokens): forward x @ W.T, input gradients dy @ W, weight
    # gradients dy.T @ x (A stored [K, M])
    ("llama.fwd.d_d", 2048, 256, 256, False, "nk", "plain"),
    ("llama.fwd.d_ffn", 2048, 704, 256, False, "nk", "plain"),
    ("llama.fwd.ffn_d", 2048, 256, 704, False, "nk", "plain"),
    ("llama.dx.d_ffn", 2048, 256, 704, False, "kn", "plain"),
    ("llama.dx.ffn_d", 2048, 704, 256, False, "kn", "plain"),
    ("llama.dw.d_d", 256, 256, 2048, True, "kn", "plain"),
    ("llama.dw.ffn_d", 704, 256, 2048, True, "kn", "plain"),
    ("llama.dw.d_ffn", 256, 704, 2048, True, "kn", "plain"),
]
SQUARE = [256, 512, 1024, 2048, 3072, 4096]
TUNE_EPI = {"gelu": "bias"}     # tune mode times the product schedules; GELU only adds pointwise work
_SPACE_LIMIT = 0                 # --smoke: try only the first schedules of each shape


def space(bl, M, N, K, a_t):
    s = g32.tune_space(bl, M, N, K, "km" if a_t else "mk")
    return s[:_SPACE_LIMIT] if _SPACE_LIMIT else s


def pin():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


# ----------------------------------------------------------------------------- probe

def probe(rows):
    """Every library slot call the rows' programs make (first calls, duels included)."""
    from truestar.kernel import library
    seen = {}
    orig = library.run

    def rec(form, by_canon, out, mats=None, *rest, **kw):     # rest: library.run's later arguments (reserve)
        A, B = library.views(form, by_canon) if mats is None else mats
        M, K = A.shape
        N = B.shape[1]
        a_t = not (A.shape[1] == 1 or A.stride(1) == 1)
        if B.shape[1] == 1 or B.stride(1) == 1:
            bl = "kn"
        elif B.stride(0) == 1:
            bl = "nk"
        else:
            bl = "other"
        epi = ("gelu" if form.gelu else "relu" if form.relu else "res" if form.res else
               "bias" if form.bias else "plain")
        if form.res and form.bias:
            epi = "resbias"
        key = (int(M), int(N), int(K), a_t, bl, epi)
        seen[key] = seen.get(key, 0) + 1
        return orig(form, by_canon, out, mats, *rest, **kw)
    library.run = rec
    try:
        sys.path.insert(0, os.path.join(HERE, "fairbench"))
        if "mlp" in rows:
            import copy
            import fb_models as M_
            from truestar import ir
            from truestar.compiler import compile_program
            m64, ins64, _ = M_.build("mlp", "infer_fp32")
            prog = ir.import_module(copy.deepcopy(m64).float().eval(), tuple(t.float() for t in ins64),
                                    name="mlp_fp32")
            cp = compile_program(prog, "cuda", "float32")
            cp([t.to("cuda", torch.float32) for t in ins64])
        n_mlp = dict(seen)
        if "llama" in rows:
            from bench_train_llama import PRESETS, Llama, TruestarSide
            d, layers, heads, ffn, vocab, seq = PRESETS["small"]
            torch.manual_seed(0)
            model = Llama(d, layers, heads, ffn, vocab, seq)
            g = torch.Generator().manual_seed(1)
            tokens = torch.randint(0, vocab, (8, seq), generator=g).cuda()
            ts = TruestarSide(model, tokens, "cuda", "float32", True, False, {})
            ts()
            torch.cuda.synchronize()
    finally:
        library.run = orig
    out = []
    for key, n in seen.items():
        row = "mlp" if key in n_mlp and n_mlp[key] == n else "llama"
        M, N, K, a_t, bl, epi = key
        out.append((f"{row}.{M}x{N}x{K}.{'t' if a_t else 'n'}{bl}.{epi}", M, N, K, a_t, bl, epi))
    return sorted(out)


# ----------------------------------------------------------------------------- operands

def operands(M, N, K, a_t, bl, epi, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)  # noqa: E731
    A = r(K, M).t() if a_t else r(M, K)          # a_t: k is the strided axis (a transposed view)
    B = r(N, K).t() if bl == "nk" else r(K, N)   # always a [K, N] view, as library.views gives
    bias = r(N) if epi in ("bias", "gelu", "relu", "resbias") else None
    res = r(M, N) if epi in ("res", "resbias") else None
    return A, B, bias, res


def cublas_fn(A, B, bias, res, epi, out):
    if epi == "gelu":
        return lambda: torch._addmm_activation(bias, A, B, use_gelu=True, out=out)
    if epi == "relu":
        return lambda: torch._addmm_activation(bias, A, B, use_gelu=False, out=out)
    if epi == "res":
        return lambda: torch.addmm(res, A, B, out=out)
    if epi == "resbias":
        return lambda: (torch.addmm(res, A, B, out=out), out.add_(bias))
    if epi == "bias":
        return lambda: torch.addmm(bias, A, B, out=out)
    return lambda: torch.mm(A, B, out=out)


def lumen_fn(A, B, bias, res, epi, out, cfg=None):
    """lumen.matmul on the library call's operands (B [K, N] view: kn or nk)."""
    if B.shape[1] == 1 or B.stride(1) == 1:
        Bm, bl = B, "kn"
    else:
        Bm, bl = B.t(), "nk"
    kw = dict(b_layout=bl, bias=bias if epi in ("bias", "gelu", "relu", "resbias") else None,
              residual=res, relu=epi == "relu", gelu=epi == "gelu", config=cfg, out=out)
    return lambda: g32.matmul(A, Bm, **kw)      # an A with a strided k axis: the km layout


def ref64(A, B, bias, res, epi):
    y = A.double() @ B.double()
    if bias is not None:
        y = y + bias.double()
    if res is not None:
        y = y + res.double()
    if epi == "relu":
        y = torch.relu(y)
    if epi == "gelu":
        y = 0.5 * y * (1 + torch.tanh(0.7978845608028654 * (y + 0.044715 * y ** 3)))
    return y


def rel(y, r):
    return float((y.double() - r).norm() / r.norm().clamp_min(1e-300))


# ----------------------------------------------------------------------------- timing

def time_ms(fn, min_ms=5.0, samples=3):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    fn()
    e1.record()
    e1.synchronize()
    n = max(1, min(2000, int(min_ms / max(e0.elapsed_time(e1), 1e-3))))
    best = float("inf")
    for _ in range(samples):
        e0.record()
        for _ in range(n):
            fn()
        e1.record()
        e1.synchronize()
        best = min(best, e0.elapsed_time(e1) / n)
    return best


def warm(fn, s=0.5):
    t = time.perf_counter() + s
    while time.perf_counter() < t:
        fn()
    torch.cuda.synchronize()


def flops(M, N, K):
    return 2.0 * M * N * K


# ----------------------------------------------------------------------------- modes

def tune(shapes):
    rows = []
    for name, M, N, K, a_t, bl, epi in shapes:
        epi = TUNE_EPI.get(epi, epi)
        A, B, bias, res = operands(M, N, K, a_t, bl, epi)
        out_c = torch.empty(M, N, device="cuda")
        out_l = torch.empty(M, N, device="cuda")
        cub = cublas_fn(A, B, bias, res, epi, out_c)
        with BL.timed_region(f"tune {name}", warm=cub):
            t_c = time_ms(cub)
            res_l, first = [], None
            same = True
            for cfg in space(bl, M, N, K, a_t):
                try:
                    f = lumen_fn(A, B, bias, res, epi, out_l, cfg)
                    f()
                except Exception as e:  # noqa: BLE001  a schedule that does not take the shape
                    print("SKIP", name, cfg, type(e).__name__, str(e)[:120], flush=True)
                    continue
                torch.cuda.synchronize()
                if first is None:
                    first = out_l.clone()
                else:
                    same = same and torch.equal(first, out_l)
                res_l.append((time_ms(f), str(cfg)))
        res_l.sort()
        row = {"shape": name, "M": M, "N": N, "K": K, "a_t": a_t, "b_layout": bl, "epi": epi,
               "cublas_ms": round(t_c, 4), "cublas_tflops": round(flops(M, N, K) / t_c / 1e9, 2),
               "best": [(round(t, 4), c) for t, c in res_l[:4]],
               "best_tflops": round(flops(M, N, K) / res_l[0][0] / 1e9, 2) if res_l else None,
               "best_over_cublas": round(t_c / res_l[0][0], 3) if res_l else None,
               "all": [(round(t, 4), c) for t, c in res_l],
               "bitwise_all_schedules": same, "n_schedules": len(res_l)}
        rows.append(row)
        print("TUNE " + json.dumps(row), flush=True)
    return rows


def gate(shapes, rounds):
    rows = []
    for name, M, N, K, a_t, bl, epi in shapes:
        A, B, bias, res = operands(M, N, K, a_t, bl, epi)
        out_c = torch.empty(M, N, device="cuda")
        out_l = torch.empty(M, N, device="cuda")
        sides = {"cublas": cublas_fn(A, B, bias, res, epi, out_c),
                 "truestar": lumen_fn(A, B, bias, res, epi, out_l)}
        with BL.cpu_phase(f"{name}: float64 check"):
            sides["truestar"]()
            sides["cublas"]()
            torch.cuda.synchronize()
            r = ref64(A, B, bias, res, epi)
            e_t, e_c = rel(out_l, r), rel(out_c, r)
            y1 = out_l.clone()
            sides["truestar"]()
            torch.cuda.synchronize()
            rerun_same = torch.equal(y1, out_l)
            del r
        assert e_t < 1e-5, (name, e_t)
        assert rerun_same, name
        G = {}
        for n, f in sides.items():
            G[n] = max(1, min(2000, int(20.0 / max(time_ms(f, 2.0, 1), 1e-3))))
        with BL.timed_region(f"gate {name}", warm=sides["truestar"]):
            row = ST.Row(list(sides), truestar=["truestar"], baselines=["cublas"], max_rounds=rounds,
                         seed=11, label=name)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for order in row.rounds(seed=11):
                got = {}
                for n in order:
                    warm(sides[n])
                    e0.record()
                    for _ in range(G[n]):
                        sides[n]()
                    e1.record()
                    e1.synchronize()
                    got[n] = [e0.elapsed_time(e1) / G[n]]
                row.add_round(got)
        smp = row.samples()
        med = {n: sorted(v)[len(v) // 2] for n, v in smp.items()}
        out = {"shape": name, "M": M, "N": N, "K": K, "a_t": a_t, "b_layout": bl, "epi": epi,
               "config": str(g32.pick_config("fma", M, N, K,
                                             torch.cuda.get_device_properties(0).multi_processor_count,
                                             b_layout=bl, a_layout="km" if a_t else "mk")),
               "cublas_ms": round(med["cublas"], 4), "truestar_ms": round(med["truestar"], 4),
               "ratio": round(med["cublas"] / med["truestar"], 3),
               "truestar_tflops": round(flops(M, N, K) / med["truestar"] / 1e9, 2),
               "cublas_tflops": round(flops(M, N, K) / med["cublas"] / 1e9, 2),
               "rel_err_truestar": e_t, "rel_err_cublas": e_c, "rerun_bitwise": rerun_same,
               "stop": row.result()}
        rows.append(out)
        print("GATE " + json.dumps({k: v for k, v in out.items() if k != "stop"}), flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="gate", choices=["tune", "gate"])
    ap.add_argument("--only", default="mlp,llama,square")
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--rounds", type=int, default=25)
    ap.add_argument("--json", default="")
    ap.add_argument("--smoke", action="store_true",
                    help="the whole setup path on a few shapes and schedules, 2 rounds; a failed probe raises "
                         "(run before any long locked job, tests/test_bench_gemm32_smoke.py)")
    a = ap.parse_args(argv)
    if a.smoke:
        global SQUARE
        SQUARE = [256]
        a.rounds = 2
    pin()
    t0 = time.perf_counter()
    groups = a.only.split(",")
    shapes = []
    if not a.no_probe and ("mlp" in groups or "llama" in groups):
        with BL.cpu_phase("probe the library calls of the rows"):
            try:
                shapes = [s for s in probe(groups) if s[0].split(".")[0] in groups]
            except Exception as e:  # noqa: BLE001  the probe is a convenience; the fallback list still times
                if a.smoke:
                    raise
                import traceback
                traceback.print_exc()
                print(f"PROBE FAILED {type(e).__name__}: {e}; using the fallback list", flush=True)
                shapes = list(FALLBACK)
        print("PROBE " + json.dumps(shapes), flush=True)
    elif "mlp" in groups:
        shapes = list(FALLBACK)
    print(f"PHASE probe {time.perf_counter() - t0:.1f} s", flush=True)
    if "square" in groups:
        for s in SQUARE:
            shapes += [(f"square.{s}.nn", s, s, s, False, "kn", "plain"),
                       (f"square.{s}.nt", s, s, s, False, "nk", "plain")]
    if a.smoke:      # one shape per (A layout, B layout) pair the run has
        seen, keep = set(), []
        for s in shapes:
            if (s[4], s[5]) not in seen:
                seen.add((s[4], s[5]))
                keep.append(s)
        shapes = keep
        global _SPACE_LIMIT
        _SPACE_LIMIT = 3
    t1 = time.perf_counter()
    if a.mode == "tune":
        with BL.cpu_phase("compile every schedule"):
            for name, M, N, K, a_t, bl, epi in shapes:
                epi = TUNE_EPI.get(epi, epi)
                for cfg in space(bl, M, N, K, a_t):
                    try:
                        g32.compile_gemm32(cfg, "fma", bl, g32.Epilogue(
                            bias=epi in ("bias", "gelu", "relu", "resbias"), residual=epi in ("res", "resbias"),
                            relu=epi == "relu", gelu=epi == "gelu"), a_layout="km" if a_t else "mk")
                    except LumenError:
                        pass
        print(f"PHASE compile {time.perf_counter() - t1:.1f} s", flush=True)
        rows = tune(shapes)
    else:
        rows = gate(shapes, a.rounds)
    print(f"PHASE timed {time.perf_counter() - t1:.1f} s", flush=True)
    meta = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "mode": a.mode,
            "lock": BL.summary()}
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"meta": meta, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
