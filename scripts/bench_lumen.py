"""Lumen E1 gate: speed and bits of Lumen PTX vs the Triton backend on tile kernels.

GPU time only: each backend's launch is captured 20 times in a CUDA graph and replayed (median of
7 replays, then the median of 3 rounds, Triton and Lumen interleaved). The desktop GPU is shared
with other agents: the script waits for nvidia-smi utilization under 60% before each round and
records the utilization it saw. Also measures cold compile time per kernel (fresh caches) and the
translation validator's time.

    python scripts/bench_lumen.py [out.json]
"""
import json
import os
import tempfile
import statistics
import subprocess
import sys
import time

import torch
from truestar import kernel as K, lumen


def gpu_util() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return -1


def suite():
    M, N = K.sym("M"), K.sym("N")
    out = []
    for dt in ("float32", "float16"):
        x = K.buffer("x", (M, N), dt); w = K.buffer("w", (N,), dt); b = K.buffer("b", (N,), dt)
        i, j = K.axis("i", M), K.axis("j", N)
        r1, r2 = K.axis("r1", N), K.axis("r2", N)
        sm = K.kernel("softmax", [K.output("y", (i, j), K.softmax_weight(x[i, j], over=j), dt)])
        mean = K.reduce_sum(r1, x[i, r1]) / K.dim(N)
        d = x[i, r2] - mean
        var = K.reduce_sum(r2, d * d) / K.dim(N)
        ln = K.kernel("layernorm", [K.output("y", (i, j), (x[i, j] - mean) * K.rsqrt(var + 1e-5) * w[j] + b[j], dt)])
        ms = K.reduce_sum(r1, x[i, r1] * x[i, r1]) / K.dim(N)
        rms = K.kernel("rmsnorm", [K.output("y", (i, j), x[i, j] * K.rsqrt(ms + 1e-6) * w[j], dt)])
        rs = K.kernel("rowsum", [K.output("y", (i,), K.reduce_sum(r1, x[i, r1]), "float32")])
        v = x[i, j]
        silu = K.kernel("silu", [K.output("y", (i, j), v * K.sigmoid(v), dt)])
        bias_relu = K.kernel("bias_relu", [K.output("y", (i, j), K.relu(v * w[j] + b[j]), dt)])
        for kname, k, shapes in (("softmax", sm, [(4096, 1024), (2048, 4096), (512, 32000)]),
                                 ("layernorm", ln, [(8192, 768), (4096, 4096), (1024, 12288)]),
                                 ("rmsnorm", rms, [(8192, 1024), (4096, 4096)]),
                                 ("rowsum", rs, [(8192, 1024), (1024, 16384)]),
                                 ("silu", silu, [(4096, 4096), (8192, 3072)]),
                                 ("bias_relu", bias_relu, [(4096, 4096)])):
            for (m, n) in shapes:
                out.append((f"{kname} {dt} {m}x{n}", k, m, n, dt))
    return out


def make_inputs(k, m, n, dt):
    tdt = getattr(torch, dt)
    ins = {}
    for b in k.inputs:
        shape = (m, n) if len(b.shape) == 2 else (n,)
        ins[b.name] = torch.randn(*shape, device="cuda").to(tdt)
    return ins


def graph_time(fn, reps=20, rounds=7):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(rounds):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000 / reps)
    return statistics.median(ts)


def cold_compile(k, ins):
    """Seconds to the first finished launch with empty caches: Triton (Truestar codegen, Triton
    compile, launch; float64 verification off) vs Lumen (codegen, validator, driver JIT, launch)."""
    from truestar.kernel import compiler
    old = {v: os.environ.get(v) for v in ("TRUESTAR_CACHE_DIR", "TRITON_CACHE_DIR", "TRUESTAR_VERIFY")}
    with tempfile.TemporaryDirectory() as d:
        os.environ["TRUESTAR_CACHE_DIR"] = os.path.join(d, "ts")
        os.environ["TRITON_CACHE_DIR"] = os.path.join(d, "tr")
        os.environ["TRUESTAR_VERIFY"] = "off"
        compiler.clear_memory_cache()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        K.compile(k, "cuda", tune=False)(**ins)
        torch.cuda.synchronize()
        tt = time.perf_counter() - t0
        from truestar.lumen import backend as lb
        lb._modules.clear()
        t0 = time.perf_counter()
        lumen.compile(k)(**ins)
        torch.cuda.synchronize()
        tl = time.perf_counter() - t0
    for v, x in old.items():
        if x is None:
            os.environ.pop(v, None)
        else:
            os.environ[v] = x
    compiler.clear_memory_cache()
    return tt, tl


def main():
    if "--tests" in sys.argv:          # the Lumen test files first (the cloud portability run)
        sys.argv.remove("--tests")
        import pytest
        code = pytest.main(["-q", "-p", "no:cacheprovider", "tests/test_lumen_core.py",
                            "tests/test_lumen_gpu.py"])
        print("[bench_lumen] lumen tests exit code", int(code), flush=True)
    res = []
    for name, k, m, n, dt in suite():
        ins = make_inputs(k, m, n, dt)
        tk = K.compile(k, "cuda", tune=False)
        t0 = time.perf_counter()
        lk = lumen.compile(k)
        a = tk(**ins)
        a = a if not isinstance(a, dict) else a["y"]
        bb = lk(**ins)["y"]
        torch.cuda.synchronize()
        compile_s = time.perf_counter() - t0
        ai = a.view(torch.int16) if a.element_size() == 2 else a.view(torch.int32)
        bi = bb.view(torch.int16) if bb.element_size() == 2 else bb.view(torch.int32)
        eq = (ai == bi).float().mean().item()
        rows = []
        for rnd in range(3):
            for _ in range(10):
                if gpu_util() < 60:
                    break
                time.sleep(0.5)
            tt = graph_time(lambda: tk(**ins))
            tl = graph_time(lambda: lk(**ins))
            rows.append((tt, tl))
        tt = statistics.median(r[0] for r in rows)
        tl = statistics.median(r[1] for r in rows)
        S = lk.last.sched
        from truestar.lumen import validate
        t0 = time.perf_counter()
        validate.check_tile(lk.prog, S, lk.last.ptx)
        vt = time.perf_counter() - t0
        ct, cl = cold_compile(k, ins)
        rec = dict(kernel=name, triton_us=round(tt, 2), lumen_us=round(tl, 2), speed=round(tt / tl, 3),
                   bitwise=round(eq, 4), mode=S.mode, BR=S.BR, BC=S.BC, W=S.W, v=S.v,
                   cold_triton_s=round(ct, 3), cold_lumen_s=round(cl, 3), validate_ms=round(vt * 1e3, 1),
                   gpu_util_after=gpu_util())
        res.append(rec)
        print(json.dumps(rec), flush=True)
    geo = 1.0
    for r in res:
        geo *= r["speed"]
    geo **= 1.0 / len(res)
    print("GEOMEAN speed (triton_time / lumen_time):", round(geo, 3))
    from truestar.lumen import driver
    print("device:", torch.cuda.get_device_name(), driver.arch(0))
    print("bitwise all equal:", all(r["bitwise"] == 1.0 for r in res))
    if len(sys.argv) > 1:
        json.dump({"rows": res, "geomean": geo, "device": torch.cuda.get_device_name(),
                   "note": "medians of 3 rounds x 7 graph replays of 20 launches; the desktop GPU is shared with other agents"},
                  open(sys.argv[1], "w"), indent=1)


main()
