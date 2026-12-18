"""The speed half of the 06-07 G0 gate: the layer norm forward statistics and the d_mean backward kernel,
Lumen against the Triton same bits path, on one GPU per run.

    # Radeon 780M (or any AMD GPU): Kiln code objects built here with the pinned LLVM (--llvm-bin, e.g. the
    # Windows copy pushed to the G14), launched through the HIP module API, against K.compile(..., "cuda",
    # math="round_once", deterministic=True) on the same inputs
    python scripts/amd_g0_speed.py --side amd --llvm-bin ..\\in\\amdprep_939f2c074\\bin --out ..\\out\\g0_speed_780m.json
    # RTX 5060 (any NVIDIA GPU, sm_80 or newer): NVIDIA Lumen (lumen.compile) against the same Triton path
    python scripts/amd_g0_speed.py --side nv --out ..\\out\\g0_speed_5060.json

Gate (ROADMAP 06-07): d_mean at least 1.5x and forward statistics at least 1.2x faster than the Triton same
bits path, on every shape. Each row also checks that the Lumen output is bitwise equal to the Triton output
on the same inputs (a speed row whose bits differ does not count). Times: the median of --rounds rounds of
--reps back to back launches after a warm up; Lumen on AMD between HIP events, everything else between torch
events. These are development numbers (laptop GPUs, unlocked clocks), not quotable ones.

Exit 0 when every row is bitwise equal and meets its threshold, 1 otherwise, 2 when nothing could run.
"""
import argparse
import glob
import json
import math
import os
import platform
import statistics
import sys
import time

import numpy as np

THRESHOLD = {"ln_stats": 1.2, "ln_dmean": 1.5}
DEFAULT_SHAPES = "8192x768,8192x1024,4096x2048,2048x4096,1024x8192"


def _torch_lib_hip():
    """The HIP runtime torch already loaded (one runtime per process), or None."""
    import torch
    d = os.path.join(os.path.dirname(torch.__file__), "lib")
    for pat in ("amdhip64*.dll", "libamdhip64.so*"):
        hits = sorted(glob.glob(os.path.join(d, pat)))
        if hits:
            return hits[0]
    return None


def _time_torch(fn, reps, rounds):
    import torch
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(rounds):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(reps):
            fn()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0 / reps)
    return statistics.median(ts)


def _outputs(r, k):
    return r if isinstance(r, dict) else {k.outputs[0].name: r}


def _bits_equal(a, b):
    import torch
    a, b = a.detach().contiguous(), b.detach().contiguous()
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    w = {4: torch.int32, 2: torch.int16}[a.element_size()]
    return bool(torch.equal(a.view(w), b.view(w)))


def entries(shapes, fold):
    """(kernel name, M, N, program builder, schedule) for every kernel and shape, under Lumen's routing."""
    from truestar.lumen.amd import corpus
    out = []
    for kname, bld in (("ln_stats", corpus.case_ln_stats), ("ln_dmean", corpus.case_ln_dmean)):
        for s in shapes:
            M, N = (int(v) for v in s.lower().split("x"))
            r = corpus.lumen_route(kname, bld, {"M": M, "N": N}, fold)
            if r is None:
                raise SystemExit(f"{kname} {s}: Lumen routes no tile kernel for it")
            out.append((kname, M, N, r[1], r[2]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--side", required=True, choices=("amd", "nv"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--shapes", default=DEFAULT_SHAPES, help="rows x columns, comma separated")
    ap.add_argument("--fold", default="", help="thread fold of the installed Triton (default: ptx.thread_fold())")
    ap.add_argument("--llvm-bin", default="", help="--side amd: the pinned LLVM bin folder (default: toolchain.find())")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    import torch
    if not torch.cuda.is_available():
        print("no GPU visible to torch")
        return 2
    from truestar import kernel as K, lumen
    from truestar.lumen import ptx
    from truestar.lumen.amd import corpus
    try:
        import triton
        tv = triton.__version__
    except ImportError:
        tv = None
    fold = a.fold or ptx.thread_fold()
    rows_out, hip, tc, gfx = [], None, None, None
    if a.side == "amd":
        from truestar.lumen.amd import hip as hipmod, kiln, sieve, toolchain
        lib = os.environ.get("TRUESTAR_HIP_LIB") or _torch_lib_hip()
        hip = hipmod.Hip(hipmod.load_library(lib) if lib else None)
        gfx = hip.arch().split(":")[0]
        tc = toolchain.find(a.llvm_bin or None, strict=True)
    rng = np.random.default_rng(a.seed)
    for kname, M, N, bld, S in entries([s for s in a.shapes.split(",") if s], fold):
        P = bld()
        env = corpus.case_env(P, {"M": M, "N": N})
        inputs = corpus.make_inputs(P, env, rng)
        tins = {P.user_names[n]: torch.from_numpy(np.ascontiguousarray(inputs[n])).cuda() for n, _, _ in P.inputs}
        tri = K.compile(P.kernel, "cuda", tune=False, **corpus.SAME_BITS_OPTS)
        t_out = _outputs(tri(**tins), P.kernel)
        t_us = _time_torch(lambda: tri(**tins), a.reps, a.rounds)
        row = {"kernel": kname, "M": M, "N": N, "mode": S.mode, "schedule": [S.BR, S.BC, S.W, S.v, S.fold],
               "triton_us": round(t_us, 3)}
        if a.side == "amd":
            text = kiln.emit(P, S, gfx, corpus.unit_spec(P), name="lumen_kern")
            b = tc.build(text, gfx)
            errs = sieve.errors(sieve.check_build(b))
            if errs:
                row["error"] = "TS1612 " + "; ".join(str(f) for f in errs)
                rows_out.append(row)
                continue
            rec = corpus.launch_record(P, S, env, inputs)
            us = []
            got = None
            for _ in range(a.rounds):
                got = hip.run(b.hsaco, "lumen_kern", rec["args"], rec["bits"], rec["grid"], rec["threads"],
                              reps=a.reps)
                us.append(got.pop("__us__"))
            l_us = statistics.median(us)
            l_out = {}
            for o, ko in zip(P.outputs, P.kernel.outputs):   # tile outputs in the kernel's output order
                arr = corpus.from_bits(got[f"p_{o.name}"], o.dtype).astype(np.float32).reshape(rec["out_shapes"][o.name])
                l_out[ko.name] = torch.from_numpy(np.ascontiguousarray(arr)).cuda()
        else:
            lk = lumen.compile(P.kernel)
            l_out = _outputs(lk(**tins), P.kernel)
            l_us = _time_torch(lambda: lk(**tins), a.reps, a.rounds)
        eq = all(_bits_equal(l_out[o.name].to(t_out[o.name].dtype).reshape(t_out[o.name].shape), t_out[o.name])
                 for o in P.kernel.outputs)
        sp = t_us / l_us if l_us > 0 else float("nan")
        row.update({"lumen_us": round(l_us, 3), "speedup": round(sp, 3), "bits_equal": eq,
                    "threshold": THRESHOLD[kname], "pass": bool(eq and sp >= THRESHOLD[kname])})
        rows_out.append(row)
        print(f"{kname:9s} {M:6d}x{N:<6d} {S.mode:8s} triton {t_us:9.2f} us  lumen {l_us:9.2f} us  "
              f"x{sp:5.2f} (need {THRESHOLD[kname]})  bits {'equal' if eq else 'DIFFER'}", flush=True)
    summary = {}
    for kname in THRESHOLD:
        sp = [r["speedup"] for r in rows_out if r["kernel"] == kname and "speedup" in r]
        summary[kname] = {"min": min(sp) if sp else None,
                          "geomean": round(math.exp(sum(math.log(x) for x in sp) / len(sp)), 3) if sp else None,
                          "threshold": THRESHOLD[kname]}
    ok = bool(rows_out) and all(r.get("pass") for r in rows_out)
    doc = {"side": a.side, "gfx": gfx, "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "triton": tv, "fold": fold, "reps": a.reps, "rounds": a.rounds, "host": platform.node(),
           "time": time.strftime("%Y-%m-%d %H:%M:%S %z"), "rows": rows_out, "summary": summary, "pass": ok}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    print(f"G0 speed half on {doc['device']}: {'PASS' if ok else 'FAIL'}; {json.dumps(summary)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
