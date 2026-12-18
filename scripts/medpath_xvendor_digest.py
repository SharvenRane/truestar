"""CUDA against ROCm digests of the 3D medical imaging path (ROADMAP 04-21, owed: the ROCm digest).

    # on each GPU (NVIDIA and AMD): every stage digest of the volume path, per engine
    python scripts/medpath_xvendor_digest.py run --out medpath_<gpu>.json
    # compare two records: exit 0 when every same_bits stage digest is equal
    python scripts/medpath_xvendor_digest.py compare medpath_nv.json medpath_amd.json
    # on the G14, both GPUs at once (tools/g14_pair_run.sh)
    bash tools/g14_pair_run.sh <commit> --nv scripts/medpath_xvendor_digest.py run --out ..\\out\\medpath_nv.json \\
        --amd scripts/medpath_xvendor_digest.py run --out ..\\out\\medpath_amd.json --compare-with ..\\out\\medpath_nv.json

The path is the one tests/test_medimg_gpu.py checks on one GPU: ``VolumePath`` over ``synthetic_volume``
with the untrained ``UNet3d`` (seed 2, zero biases, head gain 30), resampling and aggregation on the GPU.
The model runs under each engine of ``--engines``:

* ``same_bits``: ``CompiledExecutor("cuda", "float32", same_bits=True)``, the cross vendor contract
  (docs/CROSS_VENDOR.md): every stage digest must be equal on the two vendors (gated);
* ``policy_invariant``: the truestar.onpolicy mode (recorded);
* ``default``: the deterministic float32 executor (recorded: deterministic per GPU, not across vendors).

Each engine's record also carries whether its digests repeat over patch batch sizes 1 and all (gated).
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

VOL = dict(shape=(20, 40, 36), spacing=("2.0", "1.0", "1.0"), target=("1.5", "1.5", "1.5"))
ENGINES = {"same_bits": {"same_bits": True}, "policy_invariant": {"policy_invariant": True},
           "default": {"deterministic": True}}


def run_engine(name: str, device: str) -> dict:
    from truestar.compiler import CompiledExecutor
    from truestar.medpath import PatchPlan, VolumePath, synthetic_volume
    from truestar.medpath.unet3d import UNet3d

    ex = CompiledExecutor(device, "float32", **ENGINES[name])
    model = UNet3d(patch=(16, 16, 16), seed=2, zero_bias=True, head_gain=30.0, executor=ex)
    vol = synthetic_volume(VOL["shape"])
    path = VolumePath(model=model, target_spacing=VOL["target"], ops_device=device)
    t0 = time.perf_counter()
    ref = path.run(vol, VOL["spacing"])
    first = time.perf_counter() - t0
    n = len(PatchPlan.make(ref.image.shape[1:], (16, 16, 16), 0.5).patches())
    rng = np.random.default_rng(2)
    repeat = True
    for batch in (1, n):
        path.batch = batch
        repeat &= path.run(vol, VOL["spacing"], order=list(rng.permutation(n))).digests == ref.digests
    return {"digests": ref.digests, "repeats_over_batches_and_orders": bool(repeat), "first_run_s": round(first, 2),
            "patches": n}


def compare(A: dict, B: dict) -> dict:
    out = {"devices": [A.get("device"), B.get("device")], "engines": {}}
    for e in sorted(set(A["engines"]) & set(B["engines"])):
        a, b = A["engines"][e], B["engines"][e]
        if "digests" not in a or "digests" not in b:
            out["engines"][e] = {"error": a.get("error") or b.get("error")}
            continue
        stages = sorted(set(a["digests"]) | set(b["digests"]))
        out["engines"][e] = {"equal": a["digests"] == b["digests"],
                             "differing_stages": [s for s in stages if a["digests"].get(s) != b["digests"].get(s)]}
    sb = out["engines"].get("same_bits", {})
    out["pass"] = bool(sb.get("equal")) and all(
        R["engines"].get("same_bits", {}).get("repeats_over_batches_and_orders") for R in (A, B))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--device", default="cuda")
    r.add_argument("--engines", default="same_bits,policy_invariant,default")
    r.add_argument("--compare-with", default="", help="after the run, wait for this record and compare")
    r.add_argument("--wait-min", type=float, default=120)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--out", default="")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        import torch
        rec = {"device": torch.cuda.get_device_name(0) if a.device == "cuda" else a.device,
               "torch": torch.__version__, "hip": getattr(torch.version, "hip", None), "host": platform.node(),
               "time": time.strftime("%Y-%m-%d %H:%M:%S %z"), "engines": {}}
        for e in [e for e in a.engines.split(",") if e]:
            try:
                rec["engines"][e] = run_engine(e, a.device)
            except Exception as ex:   # a refusal of one engine is a record, not the end of the run
                rec["engines"][e] = {"error": f"{type(ex).__name__}: {ex}"[:600]}
            print(e, json.dumps(rec["engines"][e])[:300], flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out + ".tmp", "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        os.replace(a.out + ".tmp", a.out)
        if not a.compare_with:
            return 0 if all("error" not in v for v in rec["engines"].values()) else 1
        t0 = time.time()
        while not os.path.exists(a.compare_with):
            if time.time() - t0 > a.wait_min * 60:
                print(f"no peer record {a.compare_with} after {a.wait_min} min")
                return 2
            time.sleep(10)
        with open(a.compare_with, encoding="utf-8") as f:
            peer = json.load(f)
        res, out = compare(rec, peer), os.path.splitext(a.out)[0] + "_compare.json"
    else:
        with open(a.a, encoding="utf-8") as f:
            A = json.load(f)
        with open(a.b, encoding="utf-8") as f:
            B = json.load(f)
        res, out = compare(A, B), a.out
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
