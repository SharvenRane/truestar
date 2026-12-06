"""Whole programs in the cross vendor mode: same bits on NVIDIA and AMD, and what the mode costs.

    python scripts/xvendor_programs.py run out.json [--rounds 5] [--reps 20] [--only mlp] [--device cpu|metal]
    python scripts/bench_run.py --result out.json -- scripts/xvendor_programs.py run out.json   # gated
    python scripts/xvendor_programs.py compare a.json b.json

Models: the day one MLP and two layer causal transformer (src/truestar/dayone.py), weights and
inputs from portable draws (fingerprint.models.portable_init, portable_normal: the same bits on
every platform), in float32, float16 and bfloat16. Arms, each a compile_program on this GPU:
* det: ``deterministic=True``;
* same_bits: ``same_bits=True`` (docs/CROSS_VENDOR.md).
Per model, dtype and arm: sha256 of the batch 8 output, the error against float64, run to run
equality, and the median time of the calls at batch 32 (eager PyTorch on the same GPU too, a copy
of the model). One warm process per side: the timings of one run are comparable with each other.

Timing (a gate script of the bench pass, benchspec.GATE): after 3 warm up calls per side, ``--rounds``
rounds (default 5, benchspec.MIN_ROUNDS) in which det, same_bits and eager each run ``--reps`` calls
(default 20), the side order shuffled per round, every call synchronized and timed. Each case keeps its
raw samples, ``raw``: {side: [[ms of each call in round 0], [round 1], ...]} (the
truestar_bench_stop.Row layout), and inside the bench gate a per case preflight (benchspec.gate_case,
key ``preflight``). The bits (sha, err64, run_to_run) are taken before any timing, as before.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import statistics
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ARMS = {"det": dict(deterministic=True), "same_bits": dict(same_bits=True)}
DTYPES = ("float32", "float16", "bfloat16")


def _sha(t) -> str:
    import torch
    t = t.detach().contiguous().cpu()
    return hashlib.sha256(t.view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def _sync():
    import torch
    torch.cuda.synchronize()


def _mps_sync():
    import torch
    torch.mps.synchronize()


def time_rounds(sides, rounds: int, reps: int, sync=_sync, seed: int = 0) -> dict:
    """Raw samples {side: [[ms per call] per round]}: 3 warm up calls per side, then ``rounds`` rounds
    of ``reps`` synchronized calls per side, the side order shuffled per round."""
    for fn in sides.values():
        for _ in range(3):
            fn()
    sync()
    raw = {k: [] for k in sides}
    order = list(sides)
    rng = random.Random(seed)
    for _ in range(rounds):
        rng.shuffle(order)
        for k in order:
            fn, ts = sides[k], []
            for _ in range(reps):
                t = time.perf_counter()
                fn()
                sync()
                ts.append(1e3 * (time.perf_counter() - t))
            raw[k].append(ts)
    return raw


def median_ms(rounds_) -> float:
    return round(statistics.median(v for r in rounds_ for v in r), 4)


def run(path: str, reps: int = 20, only=None, rounds: int = 5, device: str = "cuda") -> dict:
    """Measure every case and write ``path`` (one JSON object). ``device="cpu"`` is a dry run of the
    same code without a GPU (tests); the gate pass runs on "cuda" (also ROCm through torch.cuda).
    ``device="metal"``: Truestar's Metal kernels on an Apple GPU, tensors on "mps"."""
    import torch
    from truestar import ir
    from truestar.compiler import compile_program
    from truestar.dayone import models
    from truestar.fingerprint.models import portable_init, portable_normal

    tdev = "mps" if device == "metal" else device      # the torch device of the inputs
    out = {"gpu": torch.cuda.get_device_name(0) if device == "cuda" else device, "torch": torch.__version__,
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
            sides = {}
            for arm, kw in ARMS.items():
                try:
                    cp = compile_program(prog, device, dt, **kw)
                    y = cp([x8.to(tdev)])[0]
                    y2 = cp([x8.to(tdev)])[0]
                    err = ((y.detach().cpu().double() - ref).abs().max() / ref.abs().max()).item()
                    rec[arm] = {"sha": _sha(y), "err64": err, "run_to_run": bool(torch.equal(y, y2)),
                                "fallbacks": len(getattr(cp.report, "fallbacks", []) or [])}
                    sides[arm] = (lambda cp=cp, xg=xb.to(tdev): cp([xg]))
                except Exception as e:
                    rec[arm] = {"error": f"{type(e).__name__}: {str(e)[:400]}"}
                    traceback.print_exc()
            em = copy.deepcopy(model).to(tdev).to(getattr(torch, dt)).eval()     # eager: a copy of the model
            xe = xb.to(tdev).to(getattr(torch, dt))

            def eager(em=em, xe=xe):
                with torch.no_grad():
                    return em(xe)
            sides["eager"] = eager
            import benchspec as BS
            pre = BS.gate_case(key, tf32=False)      # inside the gate: refuse a busy or shared GPU, record
            sync = _sync if device == "cuda" else _mps_sync if device == "metal" else (lambda: None)
            raw = time_rounds(sides, rounds, reps, sync=sync)
            for arm in ARMS:
                if arm in raw:
                    rec[arm]["ms_b32"] = median_ms(raw[arm])
            rec["eager_ms_b32"] = median_ms(raw["eager"])
            rec["rounds"], rec["reps"] = rounds, reps
            rec["raw"], rec["raw_unit"] = raw, "ms"
            if pre is not None:
                rec["preflight"] = pre
            del em, xe, sides
            out["cases"][key] = rec
            print(key, json.dumps({k: v for k, v in rec.items() if k != "raw"}), flush=True)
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
        rounds = int(argv[argv.index("--rounds") + 1]) if "--rounds" in argv else 5
        device = argv[argv.index("--device") + 1] if "--device" in argv else "cuda"
        only = set(argv[argv.index("--only") + 1].split(",")) if "--only" in argv else None
        run(argv[1], reps, only=only, rounds=rounds, device=device)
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
