"""Build every GPU loop shape and every Lumen GEMM schedule for NVIDIA sm_80 and sm_90 without them.

    PYTHONPATH=src python scripts/nv_compile_matrix.py --targets sm_80,sm_90 --json out.json
    PYTHONPATH=src python scripts/nv_compile_matrix.py --no-lumen          # Triton cases only

Triton path: the 19 cases of truestar.kernel.rocm_cases, planned with the target's SM count and
shared memory, compiled by Triton's NVIDIA backend, assembled by the pinned ptxas -v (registers,
spills), shared memory checked against the target. Lumen path: every default schedule generated
for the target, validated, assembled with --fmad=false. Nothing runs (TS889). Exit 1 when any
default build fails, 2 when the compile path is missing.
"""

import argparse
import json
import os
import sys
import tempfile
import time

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_nvaot_"))

from truestar.kernel import nvaot, rocm_cases  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default=",".join(nvaot.TARGETS))
    ap.add_argument("--cases", help="comma separated Triton case names (default: all)")
    ap.add_argument("--no-lumen", action="store_true")
    ap.add_argument("--no-triton", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    ok, why = nvaot.compile_available()
    if not ok:
        print(f"NVIDIA compile path unavailable: {why}")
        return 2
    want = set(a.cases.split(",")) if a.cases else None
    rows, failed = [], 0
    for arch in a.targets.split(","):
        if not a.no_triton:
            for name, k, shapes, kw in rocm_cases.cases():
                if want and name not in want:
                    continue
                t0 = time.perf_counter()
                row = dict(path="triton", target=arch, case=name)
                try:
                    b = nvaot.build(k, arch, shapes, **kw)
                    row.update(b.as_dict())
                    f = b.functions[0]
                    print(f"{arch:6} {name:34} {b.plan_kind:11} warps {f.num_warps:2} smem {f.shared:6} "
                          f"regs {f.regs:3} spill {f.spill_stores} local {f.stack_frame}"
                          f"{' +splitk' if len(b.functions) > 1 else ''}"
                          f"{' RELIEVED ' + str(b.config) if any(n.startswith('[TS890]') for n in b.notes) else ''}",
                          flush=True)
                except Exception as e:
                    failed += 1
                    row["error"] = f"{type(e).__name__}: {e}"
                    print(f"{arch:6} {name:34} FAILED {row['error'][:400]}", flush=True)
                row["seconds"] = round(time.perf_counter() - t0, 2)
                rows.append(row)
        if not a.no_lumen:
            for name, fam, cfg, kw in nvaot.lumen_cases():
                t0 = time.perf_counter()
                row = dict(path="lumen", target=arch, case=name)
                try:
                    row.update(nvaot.lumen_build(fam, cfg, kw, arch))
                    print(f"{arch:6} lumen {name:40} smem {row['smem']:6} regs {row['regs']:3} "
                          f"spill {row['spill_stores']}", flush=True)
                except Exception as e:
                    failed += 1
                    row["error"] = f"{type(e).__name__}: {e}"
                    print(f"{arch:6} lumen {name:40} FAILED {row['error'][:400]}", flush=True)
                row["seconds"] = round(time.perf_counter() - t0, 2)
                rows.append(row)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(dict(rows=rows), fh, indent=1, default=str)
    print(f"{len(rows) - failed} of {len(rows)} builds passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
