"""Compile every GPU loop shape for AMD targets without an AMD GPU (Triton's AMD backend).

    PYTHONPATH=src python scripts/rocm_compile_matrix.py --targets gfx942,gfx1100,gfx1103 --json out.json
    PYTHONPATH=src python scripts/rocm_compile_matrix.py --candidates     # every tuning candidate too

For each case of truestar.kernel.rocm_cases and each target: the loop shape, the default launch
config planned with the target's CUs and LDS, and per compiled function the wave size, lanes per
program, LDS bytes, VGPRs, spills and scratch, or the code that refused it. Nothing runs: every
result is compiled only (TS885). Exit 1 when a default config does not compile.
"""

import argparse
import json
import os
import sys
import tempfile
import time

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_rocm_"))

from truestar.kernel import rocm, rocm_cases  # noqa: E402


def _one(arch, name, candidates):
    """One (target, case) row: (row, printed lines, 1 when its default launch did not compile).
    Module level and free of shared state, so a worker process runs it."""
    for cname, k, shapes, kw in rocm_cases.cases():
        if cname == name:
            break
    else:
        raise KeyError(name)
    lines, failed = [], 0
    t0 = time.perf_counter()
    row = dict(target=arch, case=name)
    try:
        b = rocm.build(k, arch, shapes, **kw)
        row.update(b.as_dict())
        row.pop("kernel", None)
        f = b.functions[0]
        lines.append(f"{arch:8} {name:34} {b.plan_kind:11} {str(b.config):92} wave {b.target.wave} "
                     f"lanes {f.lanes:4} lds {f.lds:6} vgpr {f.vgprs:3} spill {f.vgpr_spills} scratch {f.scratch}"
                     f"{' +splitk' if len(b.functions) > 1 else ''}")
    except Exception as e:
        failed = 1
        row["error"] = f"{type(e).__name__}: {e}"
        lines.append(f"{arch:8} {name:34} FAILED {row['error'][:300]}")
    row["seconds"] = round(time.perf_counter() - t0, 2)
    if candidates:
        cands = []
        for cfg, res in rocm.build_candidates(k, arch, shapes, **kw):
            if isinstance(res, Exception):
                cands.append(dict(config=cfg, refused=f"{type(res).__name__}: {str(res)[:300]}"))
            else:
                f = res.functions[0]
                cands.append(dict(config=cfg, lds=f.lds, vgprs=f.vgprs, scratch=f.scratch))
        row["candidates"] = cands
        n_bad = sum("refused" in c for c in cands)
        lines.append(f"         candidates: {len(cands)} built, {n_bad} refused"
                     + "".join(f"\n           refused {c['config']}: {c['refused'][:200]}" for c in cands if "refused" in c))
    return row, lines, failed


def _pool(jobs):
    """A process pool of ``jobs`` workers (fork where the platform has it: no second import of
    Triton), or None for one job. Each case compiles in its own process: Triton's front end holds
    the GIL, so threads would take turns."""
    if jobs <= 1:
        return None
    import concurrent.futures as cf
    import multiprocessing as mp
    ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
    return cf.ProcessPoolExecutor(max_workers=jobs, mp_context=ctx)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default=",".join(rocm.TARGETS))
    ap.add_argument("--cases", help="comma separated case names (default: all)")
    ap.add_argument("--candidates", action="store_true", help="also build every tuning candidate")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1),
                    help="cases built at once, each in a process of its own (default: the CPUs, at most 8); "
                         "the rows and their order do not depend on it")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    ok, why = rocm.compile_available()
    if not ok:
        print(f"AMD compile path unavailable: {why}")
        return 2
    want = set(a.cases.split(",")) if a.cases else None
    work = [(arch, name) for arch in a.targets.split(",")
            for name, _k, _s, _kw in rocm_cases.cases() if not want or name in want]
    rows, failed = [], 0
    pool = _pool(min(a.jobs, len(work)))
    try:
        if pool is None:
            results = (_one(arch, name, a.candidates) for arch, name in work)
        else:
            results = pool.map(_one, [w[0] for w in work], [w[1] for w in work], [a.candidates] * len(work))
        for row, lines, bad in results:
            failed += bad
            print("\n".join(lines), flush=True)
            rows.append(row)
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(dict(rows=rows), fh, indent=1, default=str)
    print(f"{len(rows) - failed} of {len(rows)} default launches compiled")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
