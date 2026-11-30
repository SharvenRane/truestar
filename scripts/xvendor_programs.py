"""Whole programs in the cross vendor mode: same bits on NVIDIA and AMD, and what the mode costs.

    python scripts/xvendor_programs.py run out.json [--reps 20]
    python scripts/xvendor_programs.py compare a.json b.json

Models: the day one MLP and two layer causal transformer (src/truestar/dayone.py), weights and
inputs from portable draws (fingerprint.models.portable_init, portable_normal: the same bits on
every platform), in float32, float16 and bfloat16. Arms, each a compile_program on this GPU:
* det: ``deterministic=True``;
* same_bits: ``same_bits=True`` (docs/CROSS_VENDOR.md).
Per model, dtype and arm: sha256 of the batch 8 output, the error against float64, run to run
equality, and the median time of 20 calls at batch 32 (eager PyTorch on the same GPU too). One
warm process per side: the timings of one run are comparable with each other.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
import time
import traceback

ARMS = {"det": dict(deterministic=True), "same_bits": dict(same_bits=True)}
DTYPES = ("float32", "float16", "bfloat16")


def _sha(t) -> str:
    import torch
    t = t.detach().contiguous().cpu()
    return hashlib.sha256(t.view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def _median_ms(fn, reps: int) -> float:
    import torch
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return round(1e3 * statistics.median(ts), 4)


def run(path: str, reps: int = 20, only=None) -> dict:
    import torch
    from truestar import ir
    from truestar.compiler import compile_program
    from truestar.dayone import models
    from truestar.fingerprint.models import portable_init, portable_normal

    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "hip": getattr(torch.version, "hip", None), "cases": {}}
    for mi, (name, model, shape) in enumerate(models()):
        if name == "cnn" or (only and name not in only):
            continue
        portable_init(model, 100 + mi)
        x8 = portable_normal(0, 10 + mi, (8,) + tuple(shape[1:]))
        xb = portable_normal(0, 20 + mi, (32,) + tuple(shape[1:]))
        wsha = hashlib.sha256(b"".join(_sha(p).encode() for p in model.parameters())).hexdigest()[:16]
        B = torch.export.Dim("B", min=1, max=256)
        prog = ir.import_module(model.float().eval(), (x8,), dynamic_shapes=({0: B},))
        with torch.no_grad():
            ref = model.double()(x8.double())
            model.float()
        for dt in DTYPES:
            key = f"{name}_{dt}"
            rec = {"weights": wsha, "inputs": _sha(x8)}
            for arm, kw in ARMS.items():
                try:
                    cp = compile_program(prog, "cuda", dt, **kw)
                    y = cp([x8.cuda()])[0]
                    y2 = cp([x8.cuda()])[0]
                    err = ((y.detach().cpu().double() - ref).abs().max() / ref.abs().max()).item()
                    xg = xb.cuda()
                    rec[arm] = {"sha": _sha(y), "err64": err, "run_to_run": bool(torch.equal(y, y2)),
                                "fallbacks": len(getattr(cp.report, "fallbacks", []) or []),
                                "ms_b32": _median_ms(lambda: cp([xg]), reps)}
                except Exception as e:
                    rec[arm] = {"error": f"{type(e).__name__}: {str(e)[:400]}"}
                    traceback.print_exc()
            try:
                with torch.no_grad():
                    em = model.cuda().to(getattr(torch, dt))
                    xe = xb.cuda().to(getattr(torch, dt))
                    rec["eager_ms_b32"] = _median_ms(lambda: em(xe), reps)
            finally:
                model.float().cpu()
            out["cases"][key] = rec
            print(key, json.dumps(rec), flush=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def compare(a: dict, b: dict) -> dict:
    res = {}
    names = [n for n in a["cases"] if n in b["cases"]]
    same_in = [n for n in names if (a["cases"][n]["weights"], a["cases"][n]["inputs"])
               == (b["cases"][n]["weights"], b["cases"][n]["inputs"])]
    for arm in ARMS:
        res[arm] = [n for n in same_in if a["cases"][n].get(arm, {}).get("sha")
                    and a["cases"][n][arm]["sha"] == b["cases"][n].get(arm, {}).get("sha")]
    res["cases"] = len(names)
    res["other_inputs"] = [n for n in names if n not in same_in]
    return res


def main(argv):
    if argv[:1] == ["run"]:
        reps = int(argv[argv.index("--reps") + 1]) if "--reps" in argv else 20
        run(argv[1], reps)
        return 0
    if argv[:1] == ["compare"]:
        a, b = (json.load(open(p)) for p in argv[1:3])
        print(a["gpu"], "|", b["gpu"])
        r = compare(a, b)
        for arm in ARMS:
            print(f"{arm}: {len(r[arm])} of {r['cases']} bitwise equal")
        for n in a["cases"]:
            x, y = a["cases"][n], b["cases"][n]
            row = [n]
            for arm in ARMS:
                xa, ya = x.get(arm, {}), y.get(arm, {})
                row.append(f"{arm} {'EQ' if n in r[arm] else 'ne'} "
                           f"{xa.get('sha', xa.get('error', '?'))[:40]} {ya.get('sha', ya.get('error', '?'))[:40]}")
            row.append("ms det/same/eager " + " ".join(
                f"{z.get('det', {}).get('ms_b32')}/{z.get('same_bits', {}).get('ms_b32')}/{z.get('eager_ms_b32')}"
                for z in (x, y)))
            print(" | ".join(row))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
