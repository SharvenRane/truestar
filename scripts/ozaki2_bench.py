"""Ozaki scheme II measurements on one GPU (docs/OZAKI2.md): GEMM counts, the GPU tests, the
portable CRT matmul per tile config against plain fp16, and the float64 verification matmul
(sliced vs CRT). Every part writes under --out.

    PYTHONPATH=src python scripts/ozaki2_bench.py --out out [--parts gemmcfg,tests,counts,f64]
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))


def run(cmd, log):
    t = time.perf_counter()
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONPATH="src"))
    print(f"[ozaki2_bench] {' '.join(cmd[1:3])} exit={r.returncode} {time.perf_counter() - t:.0f} s", flush=True)


def gemmcfg(out):
    """Time the portable CRT matmul per tile config against plain fp16, 7 cuBLAS int8 GEMMs and
    the digit kernel's standalone shape (all bits equal across configs: integer GEMMs)."""
    import torch
    import triton
    from truestar.kernel import ozaki2 as O
    rows = []
    for M, N, K in [(4096, 4096, 4096), (2048, 4096, 1024), (8192, 1024, 256), (64, 2048, 2048)]:
        a = torch.randn(M, K, device="cuda").half()
        w = torch.randn(N, K, device="cuda").half()
        b = w.t()
        row = {"shape": [M, N, K], "n": O.gemm_count(K)}
        row["fp16_mm_us"] = triton.testing.do_bench(lambda: a @ b, rep=50) * 1e3
        a8 = torch.randint(-100, 100, (M, K), device="cuda", dtype=torch.int8)
        b8 = torch.randint(-100, 100, (N, K), device="cuda", dtype=torch.int8).t()
        try:
            row["int_mm_x_n_us"] = triton.testing.do_bench(lambda: torch._int_mm(a8, b8), rep=50) * 1e3 * row["n"]
        except Exception as e:  # recorded
            row["int_mm_x_n_us"] = str(e)[:100]
        ref = None
        for blk, wp, st in [((128, 128, 64), 8, 3), ((128, 128, 128), 8, 3), ((128, 256, 64), 8, 3),
                            ((256, 128, 128), 8, 3), ((128, 128, 128), 4, 4), ((64, 128, 128), 4, 4),
                            ((64, 64, 64), 4, 3), ((32, 128, 64), 4, 3)]:
            key = f"{blk[0]}x{blk[1]}x{blk[2]}w{wp}s{st}"
            try:
                f = lambda: O.crt_matmul(a, b, 21, 21, False, False, False, blk, wp, st)[0]  # noqa: E731
                y = f()
                if ref is None:
                    ref = y
                assert torch.equal(ref.view(torch.int32), y.view(torch.int32))
                row[key] = triton.testing.do_bench(f, rep=50) * 1e3
            except Exception as e:  # recorded
                row[key] = f"{type(e).__name__}: {str(e)[:80]}"
        rows.append(row)
        print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    json.dump(rows, open(os.path.join(out, "gemmcfg.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--parts", default="gemmcfg,tests,counts,f64")
    ap.add_argument("--f64-sizes", default="1024,2048,4096")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    parts = args.parts.split(",")
    py = sys.executable
    if "counts" in parts:
        from truestar.kernel import ozaki2 as O
        rows = []
        for K in (64, 1024, 4096, 8192, 16384):
            rows.append({"K": K, "portable_crt_gemms": O.gemm_count(K),
                         "digits_gemms_per_64_block": 6, "digits_full_3x3": 9})
        for s in range(6, 11):
            bits = 7 * s - 1
            rows.append({"float64_digits": s, "sliced_gemms": s * (s + 1) // 2,
                         "crt_gemms_K4096_same_bits": O.moduli_for(4096, bits, bits)})
        json.dump(rows, open(os.path.join(args.out, "counts.json"), "w"), indent=1)
        print(json.dumps(rows), flush=True)
    if "gemmcfg" in parts:
        gemmcfg(args.out)
    if "tests" in parts:
        run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_ozaki2_gpu.py",
             "tests/test_ozaki2.py"], os.path.join(args.out, "tests.log"))
    if "f64" in parts:
        run([py, "scripts/bench_sliced_f64.py", "--sizes", args.f64_sizes, "--cpu-max", "2048",
             "--out", os.path.join(args.out, "f64.json")], os.path.join(args.out, "f64.log"))

if __name__ == "__main__":
    main()
