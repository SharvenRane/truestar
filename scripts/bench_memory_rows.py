"""GPU and host memory of the fair benchmark rows: Truestar against PyTorch eager and torch.compile.

    python scripts/bench_memory_rows.py --fb FAIR_BENCH_DIR \\
        [--rows mlp:infer_fp32,...] [--tools truestar,eager,compile_default] [--src name=path ...] --json out.json
    python scripts/bench_memory_rows.py --one mlp:infer_fp32 --tool truestar --fb ... --out r.json

Every (row, tool, tree) runs in a new process with empty cache directories. Bytes are measured with
torch's caching allocator statistics above what the process held once the model and its inputs sat
on the GPU (``base``), so every tool is charged only for what its call needs:

* ``first_peak_mib``: peak during the build and the first call. For Truestar this includes the float64
  first call check, which only takes GPU memory the device has free (it moves to the host otherwise).
* ``steady_peak_mib``: peak of one call after the first call and two warm up calls (what a loop of
  calls needs on top of its weights and inputs).
* ``reserved_after_first_mib``: what the caching allocator still holds after the first call.
* ``host_peak_mib``: the process's peak resident set (Windows peak working set, Linux ru_maxrss).
* ``min_budget``: with ``--budget``, the row also runs in a process whose GPU allocations are capped
  at base plus the steady peak of the best PyTorch tool times ``--budget`` (torch's per process
  memory fraction); ``ran`` says whether the build, the first call and its check completed.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MiB = 2 ** 20


def host_peak_bytes() -> int:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return int(c.PeakWorkingSetSize)
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def one(a):
    sys.path.insert(0, os.path.join(a.fb, "scripts"))
    import torch
    import fb_models as M
    import fb_torch as FT
    w, cfg = a.one.split(":")
    res = {"row": a.one, "tool": a.tool, "host_after_torch_mib": host_peak_bytes() / MiB}
    if a.cap_mib:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.cap_mib * MiB / total))
        res["cap_mib"] = a.cap_mib
    FT.pin(cfg)
    m64, ins64, target = M.build(w, cfg)
    torch.cuda.synchronize()
    builder = FT.truestar_tool if a.tool.startswith("truestar") else FT.torch_tool
    t0 = time.perf_counter()
    try:
        R = builder(w, cfg, a.tool, m64, ins64, target)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = R.first() if R.first is not None else R.call()
        torch.cuda.synchronize()
        res["first_s"] = time.perf_counter() - t0
        res["first_peak_mib"] = (torch.cuda.max_memory_allocated() - base) / MiB
        res["reserved_after_first_mib"] = torch.cuda.memory_reserved() / MiB
        del out
        for _ in range(2):
            R.call()
        torch.cuda.synchronize()
        base2 = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = R.call()
        torch.cuda.synchronize()
        res["steady_peak_mib"] = (torch.cuda.max_memory_allocated() - base2) / MiB
        res["steady_base_mib"] = base2 / MiB
        res["base_mib"] = base / MiB
        res["ran"] = True
        cp = getattr(R, "cp", None)
        if cp is not None:
            res["verify_s"] = getattr(cp, "verify_seconds", 0.0) + getattr(cp, "kernel_verify_seconds", 0.0)
    except Exception as e:     # noqa: BLE001 (a refused or out of memory row is a result)
        res["ran"] = False
        res["error"] = f"{type(e).__name__}: {str(e)[:400]}"
    res["host_peak_mib"] = host_peak_bytes() / MiB
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


def _child(a, row, tool, src, cap=0.0):
    d = tempfile.mkdtemp(prefix="tsmem_")
    env = dict(os.environ, TRUESTAR_CACHE_DIR=d, TORCHINDUCTOR_CACHE_DIR=os.path.join(d, "inductor"),
               TRUESTAR_IMAGES="0")   # the plan path, as tests/test_memory_rows.py measures it
    if src:
        env["PYTHONPATH"] = os.pathsep.join([os.path.abspath(src), HERE])
    out = os.path.join(d, "_mem.json")
    cmd = [sys.executable, os.path.abspath(__file__), "--one", row, "--tool", tool, "--fb", a.fb, "--out", out]
    if cap:
        cmd += ["--cap-mib", str(cap)]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=a.timeout)
    if not os.path.exists(out):
        return {"row": row, "tool": tool, "ran": False, "error": (p.stderr or p.stdout)[-600:].replace(chr(10), " | ")}
    return json.load(open(out))


# tools a row has (fb_torch.TOOLS without importing torch here); "eager" stands for sdpa_efficient on attn
_ROW_TOOLS = {"attn": {"eager": "sdpa_efficient", "compile_default": "compile_maxat"},
              "kvattn": {"eager": "sdpa_efficient", "compile_default": "compile_maxat"}}


def orchestrate(a):
    srcs = [x.split("=", 1) for x in a.src] or [["this", None]]
    rows = []
    for row in a.rows.split(","):
        found = {}
        for tool in a.tools.split(","):
            tool = _ROW_TOOLS.get(row.split(":")[0], {}).get(tool, tool)
            for name, src in (srcs if tool.startswith("truestar") else srcs[:1]):
                r = _child(a, row, tool, src)
                r["src"] = name
                found[(tool, name)] = r
                rows.append(r)
                if r.get("ran"):
                    print(f"{row:22s} {tool:16s} {name:7s} first {r['first_peak_mib']:9.1f}  steady "
                          f"{r['steady_peak_mib']:9.1f}  reserved {r['reserved_after_first_mib']:9.1f}  host "
                          f"{r['host_peak_mib']:8.0f} MiB  base {r['base_mib']:8.1f}", flush=True)
                else:
                    print(f"{row:22s} {tool:16s} {name:7s} FAILED {r.get('error', '')[:300]}", flush=True)
        if a.budget:
            torch_rows = [r for (t, _), r in found.items() if not t.startswith("truestar") and r.get("ran")]
            if torch_rows:
                best = min(torch_rows, key=lambda r: r["steady_peak_mib"])
                for name, src in srcs:
                    ts = found.get(("truestar", name))
                    if not ts or not ts.get("ran"):
                        continue
                    cap = ts["base_mib"] + best["steady_peak_mib"] * a.budget + 600   # + CUDA context slack
                    r = _child(a, row, "truestar", src, cap)
                    r.update(src=name, budget_of=best["tool"], budget_factor=a.budget)
                    rows.append(r)
                    print(f"{row:22s} truestar capped {name:7s} at {cap:.0f} MiB ({a.budget}x {best['tool']} "
                          f"steady): ran {r.get('ran')} {r.get('error', '')[:200]}", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fb", required=True)
    ap.add_argument("--one")
    ap.add_argument("--tool", default="truestar")
    ap.add_argument("--out")
    ap.add_argument("--cap-mib", type=float, default=0.0)
    ap.add_argument("--rows", default="mlp:infer_fp32,mlp:infer_bf16,mlp:train_fp32,tel:infer_fp32,tel:infer_bf16,"
                                      "tel:train_fp32,resnet18:infer_fp32,resnet18:infer_bf16,resnet18:train_fp32,"
                                      "decode:b8_n8192,matmul:bf16_4096,attn:bf16_causal")
    ap.add_argument("--tools", default="truestar,eager,compile_default")
    ap.add_argument("--src", nargs="*", default=[])
    ap.add_argument("--budget", type=float, default=0.0)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.one:
        one(a)
    else:
        orchestrate(a)


if __name__ == "__main__":
    main()
