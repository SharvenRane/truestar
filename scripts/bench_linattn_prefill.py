"""Prefill A/B on one GPU: the one pass chunk kernel against the two pass prefill (``_la_carry`` and
``_la_emit``, carry ``state`` and ``proj``), strict float32 and TF32 dots, float32 and 16 bit
inputs, and fla's chunk kernel when fla imports (its float32 dots are TF32). Every arm is replayed
from a CUDA graph (GPU time) and also timed as the whole ``linear_attention`` call for the default
config; arms interleave in a shuffled order per round with ``--warm`` seconds of that arm right
before each timed round; median, min, max and interquartile range over ``--rounds``. Every arm's
output and final state are compared with the float64 recurrence and with a second run bit for bit,
and each row carries the roofline numbers (multiply adds of the recurrence per second, bytes of
scratch per second) so a result above the hardware is caught.

    python scripts/bench_linattn_prefill.py --rounds 20 --out results/linattn_prefill/ab.json
    python scripts/bench_linattn_prefill.py --sweep --warm 0.25 --out results/linattn_prefill/sweep.json
    python scripts/bench_linattn_prefill.py --dry          (every arm and check once, nothing timed)

``--sweep`` times the tile choices of the two pass kernels (pass 1 and pass 2 value blocks and
warps, chunk 16, 32 and 64) against the one pass kernel's pinned config; the fastest tile per
(key block, TF32) goes into ``triton_kernels.TILES`` and, if it beats the one pass kernel,
``TWO_PASS_MIN_T`` is set. The sweep times the kernel launches directly (``forward`` and
``forward2``, no CUDA graphs): a graph keeps its scratch buffers, and the graphs of about 80 tiles
at once took more memory than a 16 GB GPU has (2026-11-28: the driver then failed a launch with
SKEDCHECK05_LOCAL_MEMORY_TOTAL_SIZE). Run on an idle GPU only (tools/gpulock.py on the desktop).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import statistics
import subprocess
import time

import torch

from truestar.linattn import linear_attention, reference
from truestar.linattn.chunked import chunk_loop
from truestar.linattn import triton_kernels as TK

SHAPES = {
    # name: (rule, B, T, H, dk, dv)
    "gdn_real": ("delta", 2, 2048, 16, 128, 128),   # a Qwen3.5 class layer: key 128, value 128
    "gdn_64": ("delta", 4, 2048, 16, 64, 64),
    "ssd_real": ("add", 2, 2048, 32, 128, 64),      # a Mamba 2 class layer: state 128, head 64
    "ssd_64": ("add", 4, 2048, 16, 64, 64),
    "gdn_long": ("delta", 1, 8192, 16, 128, 128),
}
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def _smi():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
    except Exception:   # noqa: BLE001
        return None


def _inputs(rule, B, T, H, dk, dv, dtype, seed=0):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(B, T, H, dk, generator=gen)
    k = torch.randn(B, T, H, dk, generator=gen)
    v = torch.randn(B, T, H, dv, generator=gen)
    if rule == "delta":
        q = q / q.norm(dim=-1, keepdim=True)
        k = k / k.norm(dim=-1, keepdim=True)
        beta = torch.rand(B, T, H, generator=gen).cuda()
    else:
        q, k = q / dk ** 0.5, k / dk ** 0.5
        beta = None
    g = (-torch.rand(B, T, H, generator=gen) * 0.5 - 0.01).cuda()      # log decays in [-0.51, -0.01]
    return q.cuda().to(dtype), k.cuda().to(dtype), v.cuda().to(dtype), g, beta


def _graphed(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        fn()
    return gr.replay


DRY = False
COMPILE = False


def _time_arms(arms, rounds, inner, warm_s, seed=0):
    if DRY:   # --dry: every arm runs once, nothing is timed (a correctness run on a busy GPU)
        for fn in arms.values():
            fn()
        torch.cuda.synchronize()
        return {}
    rng = random.Random(seed)
    times = {n: [] for n in arms}
    names = list(arms)
    for _ in range(rounds):
        rng.shuffle(names)
        for n in names:
            fn = arms[n]
            t_end = time.perf_counter() + warm_s
            while time.perf_counter() < t_end:
                fn()
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(inner):
                fn()
            torch.cuda.synchronize()
            times[n].append(1e3 * (time.perf_counter() - t) / inner)
    out = {}
    for n, ts in times.items():
        ts = sorted(ts)
        q1, q3 = ts[len(ts) // 4], ts[(3 * len(ts)) // 4]
        out[n] = {"median_ms": statistics.median(ts), "min_ms": ts[0], "max_ms": ts[-1], "iqr_ms": q3 - q1,
                  "rounds": len(ts)}
    return out


def _rel(got, want):
    return (got.double() - want).abs().max().item() / (want.abs().max().item() or 1.0)


def _roofline(rule, B, T, H, dk, dv, chunk, ms, state_bytes):
    """Multiply adds the chunked recurrence needs (state dots 2 dk dv per step, 3 with the query
    projection, plus the chunk's own C (dk + dv) per step) per second of the median, and scratch
    bytes written and read per second: compare with the GPU's FMA rate and memory bandwidth."""
    fma = B * H * T * (3 * dk * dv + chunk * (dk + dv) + (chunk * (dk + dv) if rule == "delta" else 0))
    return {"gfma_per_s": fma / (ms * 1e-3) / 1e9, "scratch_gb_per_s": 2 * state_bytes / (ms * 1e-3) / 1e9}


def _check(fn, o64, S64):
    o, S = fn()
    o2, S2 = fn()
    return {"o": _rel(o, o64), "S": _rel(S, S64), "bitwise_repeat": bool(torch.equal(o, o2) and torch.equal(S, S2))}


def _fla_arm(rule, q, k, v, g, beta):
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from fla.ops.simple_gla import chunk_simple_gla
    except Exception as e:   # noqa: BLE001
        return f"fla not importable: {type(e).__name__}: {e}"
    if rule == "delta":
        return lambda: chunk_gated_delta_rule(q, k, v, g=g, beta=beta, scale=1.0, output_final_state=True)
    return lambda: chunk_simple_gla(q, k, v, g=g, scale=1.0, output_final_state=True)


def ab(shapes, dtypes, rounds, inner, warm):
    rows = {}
    for sname, dname in itertools.product(shapes, dtypes):
        rule, B, T, H, dk, dv = SHAPES[sname]
        q, k, v, g, beta = _inputs(rule, B, T, H, dk, dv, DTYPES[dname])
        with torch.no_grad():
            o64, S64 = reference.recurrent(*(None if t is None else t.double() for t in (q, k, v, g, beta)), rule=rule)
        arms, checks, notes = {}, {}, {}
        for tf32 in (False, True):
            for nm, kw in (("one_pass", dict(passes=1)), ("two_pass_state", dict(passes=2, carry="state")),
                           ("two_pass_proj", dict(passes=2, carry="proj"))):
                name = nm + ("_tf32" if tf32 else "")

                def fn(kw=kw, tf32=tf32):
                    return linear_attention(q, k, v, g, beta, rule=rule, scale=1.0, allow_tf32=tf32,
                                            output_final_state=True, **kw)
                try:
                    checks[name] = _check(fn, o64, S64)
                except Exception as e:   # noqa: BLE001
                    notes[name] = f"refused: {str(e).splitlines()[0][:200]}"
                    continue
                arms[name] = fn
                arms[name + "_graph"] = _graphed(fn)
        fla = _fla_arm(rule, q.float(), k.float(), v.float(), g, beta)
        if isinstance(fla, str):
            notes["fla"] = fla
        else:
            try:
                o, S = fla()
                checks["fla"] = {"o": _rel(o, o64), "S": _rel(S, S64)}
                arms["fla"] = fla
                arms["fla_graph"] = _graphed(fla)
            except Exception as e:   # noqa: BLE001
                notes["fla"] = f"failed: {type(e).__name__}: {str(e).splitlines()[0][:200]}"
        if COMPILE:
            # the chunked PyTorch form (batched products, chunk 64) under torch.compile max autotune
            def chunked_fn(q, k, v, g, beta):
                return chunk_loop(q, k, v, g, beta, rule=rule, chunk=64, scale=1.0, batched=True)
            try:
                t0 = time.perf_counter()
                cf = torch.compile(chunked_fn, mode="max-autotune", dynamic=False)
                with torch.no_grad():
                    cf(q, k, v, g, beta)
                notes["compile_s"] = round(time.perf_counter() - t0, 1)
                def fc(cf=cf):
                    # max-autotune replays CUDA graphs whose outputs the next replay overwrites: mark
                    # the step and copy the results out (the copy is in this arm's time)
                    torch.compiler.cudagraph_mark_step_begin()
                    o, S = cf(q, k, v, g, beta)
                    return o.clone(), S.clone()
                with torch.no_grad():
                    checks["compile_chunked"] = _check(fc, o64, S64)
                arms["compile_chunked"] = fc
            except Exception as e:   # noqa: BLE001
                notes["compile_chunked"] = f"failed: {type(e).__name__}: {str(e).splitlines()[0][:200]}"
        with torch.no_grad():
            times = _time_arms(arms, rounds, inner, warm)
        nch = -(-T // TK.DET_CHUNK)
        roof = {n: _roofline(rule, B, T, H, dk, dv, TK.DET_CHUNK, t["median_ms"],
                             4 * B * H * nch * dk * dv if "state" in n else 0)
                for n, t in times.items() if n.endswith("_graph") and not n.startswith("fla")}
        row = {"shape": dict(zip(("rule", "B", "T", "H", "dk", "dv"), SHAPES[sname])), "dtype": dname,
               "err_vs_float64": checks, "notes": notes, "times": times, "roofline": roof}
        rows[f"{sname}/{dname}"] = row
        print(sname, dname, json.dumps(row), flush=True)
        del arms
        torch.cuda.empty_cache()
    return rows


def sweep(shapes, rounds, inner, warm):
    rows = {}
    for sname in shapes:
        rule, B, T, H, dk, dv = SHAPES[sname]
        q, k, v, g, beta = _inputs(rule, B, T, H, dk, dv, torch.float32)
        with torch.no_grad():
            o64, S64 = reference.recurrent(*(None if t is None else t.double() for t in (q, k, v, g, beta)), rule=rule)
        BK, BDV = TK._pow2(dk), TK._pow2(dv)
        for tf32 in (False, True):
            arms, checks, cfgs, notes = {}, {}, {}, {}
            base = TK.config(B, H, dk, dv, deterministic=True, allow_tf32=tf32)
            cands = [("one_pass", base)]
            for bv, w in itertools.product((16, 32, 64), (4, 8)):   # the one pass kernel's tiles
                if bv <= BDV and (bv, w) != (base["BV"], base["num_warps"]):
                    cands.append((f"one_pass_bv{bv}_w{w}", dict(base, BV=bv, num_warps=w)))
            d = TK.two_pass_config(dk, dv, deterministic=False, allow_tf32=tf32)
            # the two passes are separate launches, so their tiles are swept one at a time around the
            # default: pass 1 (value block, warps) with pass 2 at its default, then pass 2
            tiles = {(d["BV"], d["num_warps"], d["BV2"], d["warps2"])}
            tiles |= {(bv, w, d["BV2"], d["warps2"]) for bv in (16, 32, 64) for w in (4, 8)}
            tiles |= {(d["BV"], d["num_warps"], bv2, w2) for bv2 in (16, 32, 64, 128) for w2 in (4, 8)}
            for chunk, (bv, w, bv2, w2), qs1 in itertools.product((16, 32, 64), sorted(tiles), (0, 1)):
                if bv > BDV or bv2 > BDV or (chunk == 64 and not tf32 and max(bv, bv2) > 32):
                    continue   # chunk 64 with wide strict float32 tiles spills (section 4): not timed
                cands.append((f"c{chunk}_bv{bv}_w{w}_bv2{bv2}_w{w2}_{'proj' if qs1 else 'state'}",
                              {"PASSES": 2, "CHUNK": chunk, "BK": BK, "BV": bv, "num_warps": w, "BV2": bv2,
                               "warps2": w2, "QS1": qs1}))
            for name, cfg in cands:
                run = TK.forward2 if cfg.get("PASSES") == 2 else TK.forward

                def fn(run=run, cfg=cfg):
                    return run(q, k, v, g, beta, rule=rule, scale=1.0, initial_state=None, cfg=cfg, allow_tf32=tf32)
                try:
                    checks[name] = _check(fn, o64, S64)
                    arms[name] = fn
                    cfgs[name] = cfg
                except Exception as e:   # noqa: BLE001
                    notes[name] = f"failed: {type(e).__name__}: {str(e).splitlines()[0][:160]}"
            with torch.no_grad():
                times = _time_arms(arms, rounds, inner, warm)
            order = sorted(times, key=lambda n: times[n]["median_ms"])
            row = {"shape": dict(zip(("rule", "B", "T", "H", "dk", "dv"), SHAPES[sname])), "tf32": tf32,
                   "err_vs_float64": checks, "times": times, "notes": notes}
            if order:
                row.update(fastest=order[:5], one_pass_ms=times["one_pass"]["median_ms"],
                           best_ms=times[order[0]]["median_ms"], best_config=cfgs[order[0]])
            rows[f"{sname}/{'tf32' if tf32 else 'ieee'}"] = row
            print(sname, "tf32" if tf32 else "ieee", json.dumps(row), flush=True)
            del arms
            torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="gdn_real,gdn_64,ssd_real,ssd_64")
    ap.add_argument("--dtypes", default="float32,bfloat16,float16")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--inner", type=int, default=5)
    ap.add_argument("--warm", type=float, default=0.5, help="seconds of warm up before each timed round")
    ap.add_argument("--sweep", action="store_true", help="time the two pass tile choices instead of the A/B")
    ap.add_argument("--dry", action="store_true", help="run every arm and its checks once, time nothing")
    ap.add_argument("--out", default=None)
    ap.add_argument("--compile", action="store_true", help="add the chunked form under torch.compile max-autotune")
    a = ap.parse_args()
    global DRY, COMPILE
    DRY = a.dry
    COMPILE = a.compile
    os.environ.setdefault("TRUESTAR_VERIFY", "first")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    meta = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "tf32_torch": False,
            "smi_before": _smi(), "rounds": a.rounds, "inner": a.inner, "warm_s": a.warm}
    try:
        import fla
        meta["fla"] = getattr(fla, "__version__", "?")
    except Exception:   # noqa: BLE001
        meta["fla"] = None
    print("meta", json.dumps(meta), flush=True)
    res = {"meta": meta}
    if a.sweep:
        res["sweep"] = sweep(a.shapes.split(","), a.rounds, a.inner, a.warm)
    else:
        res["ab"] = ab(a.shapes.split(","), a.dtypes.split(","), a.rounds, a.inner, a.warm)
    meta["smi_after"] = _smi()
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    print("RESULT_JSON", json.dumps(res))


if __name__ == "__main__":
    main()
