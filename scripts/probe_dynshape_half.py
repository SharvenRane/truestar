"""Dynamic shapes in float16 and bfloat16: the bucketed program against the static compile, bit for bit.

    python scripts/probe_dynshape_half.py [--models encoder prefill mlp] [--dtypes float16 bfloat16]
                                          [--sizes 20] [--device cuda] [--json out.json]

For each model and dtype: one compile_dynamic (bitwise_static, deterministic), then at each of the
sizes (sequence lengths for the encoder layer and the prefill block, batch sizes for the MLP; the
bench_dynshape.py sweeps) the static compile at that shape, compared element by element (DynamicProgram.prove
does the same and raises at the first difference; this reports every shape). Every output is also
compared with float64 (the program's own first call check). Writes one row per shape.
"""
import argparse
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = {"mlp": [1, 2, 3, 5, 7, 8, 12, 16, 17, 24, 31, 32, 40, 48, 63, 64, 80, 100, 127, 128],
         "encoder": [3, 5, 8, 11, 16, 20, 27, 32, 40, 50, 64, 77, 96, 100, 128, 150, 200, 256, 300, 384],
         "prefill": [3, 5, 8, 11, 16, 20, 27, 32, 40, 50, 64, 77, 96, 100, 128, 150, 200, 256, 300, 384]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["encoder", "prefill", "mlp"])
    ap.add_argument("--dtypes", nargs="*", default=["float16", "bfloat16"])
    ap.add_argument("--sizes", type=int, default=20, help="the first N sizes of each sweep, spread out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--verify", default="bucket", help="the dynamic program's verify mode")
    ap.add_argument("--json")
    a = ap.parse_args()
    os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="tsdynhalf_"))
    sys.path.insert(0, HERE)
    import torch
    from bench_dynshape import build
    from truestar.compiler import compile_program
    from truestar.compiler.dynamic import _bit_differences, compile_dynamic
    from truestar.ir.importer import import_module
    rows = []
    for name in a.models:
        sizes = SIZES[name]
        if a.sizes < len(sizes):
            step = (len(sizes) - 1) / max(1, a.sizes - 1)
            sizes = sorted({sizes[round(i * step)] for i in range(a.sizes)})
        for dt in a.dtypes:
            model, axes, dims, shape = build(name)
            g = torch.Generator().manual_seed(1)
            xs = {n: torch.randn(*shape(n), generator=g) for n in sizes}
            t0 = time.perf_counter()
            dp = compile_dynamic(model, (xs[sizes[len(sizes) // 2]],), axes=axes, dims=dims, device=a.device, dtype=dt,
                                 verify=a.verify)
            tc = time.perf_counter() - t0
            bad = 0
            for n in sizes:
                x = xs[n].to(a.device)
                got = dp([x])
                st = compile_program(import_module(model.eval(), (xs[n],)), a.device, dt, deterministic=True)
                want = st([x])
                diffs = [_bit_differences(u, v) for u, v in zip(got, want)]
                el = sum(int(u.numel()) for u in got)
                bad += bool(sum(diffs))
                rows.append({"model": name, "dtype": dt, "size": n, "differing": sum(diffs), "elements": el})
                print(f"{name:8s} {dt:9s} {n:4d}: {sum(diffs)} of {el} differ", flush=True)
            print(f"{name:8s} {dt:9s} shapes with differences: {bad} of {len(sizes)} (dynamic compile {tc:.1f} s)",
                  flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
