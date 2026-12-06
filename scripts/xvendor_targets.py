"""Compile only readiness of the cross vendor mode on GPUs we do not have (no GPU needed).

    PYTHONPATH=src python scripts/xvendor_targets.py --targets gfx942,gfx1103,sm_80,sm_90 --json t.json

Every case of kernel/rocm_cases.py built with ``same_bits=True`` (rocm.build, nvaot.build) for each
target: whether it builds, scratch or local memory per lane or thread (spills: speed, not bits), and
on AMD the matrix instructions in the ISA (an FMA dot has none; MFMA float32 instructions on a
float32 case are the first thing to check on real CDNA hardware, docs/CROSS_VENDOR.md).
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="gfx942,gfx1103,sm_80,sm_90")
    ap.add_argument("--json", default=None)
    ap.add_argument("--skip", default="", help="comma separated case names to leave out (recorded as skipped), "
                    "e.g. a case whose compile needs more memory than the build machine allows")
    a = ap.parse_args(argv)
    skip = {c for c in a.skip.split(",") if c}
    from truestar.kernel import nvaot, rocm
    from truestar.kernel.rocm_cases import cases
    rows = []
    for arch in a.targets.split(","):
        for name, k, shapes, kw in cases():
            kw = {x: y for x, y in kw.items() if x == "allow_tf32"}
            row = {"target": arch, "case": name}
            if name in skip:
                row.update(ok=None, skipped="--skip")
                rows.append(row)
                print(json.dumps(row), flush=True)
                continue
            try:
                if arch.startswith("gfx"):
                    b = rocm.build(k, arch, shapes, same_bits=True, **kw)
                    row["spill_bytes"] = max(f.scratch for f in b.functions)
                    ops = {}
                    for f in b.functions:
                        for m, c in f.matrix_ops.items():
                            ops[m] = ops.get(m, 0) + c
                    row["matrix_ops"] = ops
                else:
                    b = nvaot.build(k, arch, shapes, same_bits=True, **kw)
                    row["spill_bytes"] = max(f.stack_frame for f in b.functions)
                row["config"] = b.config
                row["ok"] = True
            except Exception as e:
                row["ok"] = False
                row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            rows.append(row)
            print(json.dumps(row), flush=True)
    ok = sum(r["ok"] for r in rows)
    print(f"built {ok} of {len(rows)}; spilling: "
          + ", ".join(f"{r['target']} {r['case']} {r['spill_bytes']} B" for r in rows if r.get("spill_bytes")))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rows, fh, indent=1)
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
