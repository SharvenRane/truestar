"""CPU definition of the cross vendor mode's bits for the cases it can emulate (no GPU).

    python scripts/xvendor_sim.py out.json [gpu.json ...]

Same cases, inputs and hashes as scripts/xvendor_bits.py (arm same_bits), computed without a GPU by
independent paths: the tile and window cases by the numba kernel backend with the same options
(round once math, order free sums), the float16, bfloat16 and TF32 linear layers by
tcexact.emulate_matmul (the NumPy twin of the exact blocks, K block 64) and a float32 epilogue
(+ bias, relu, one rounding to the output dtype). With GPU files given, prints which cases each
GPU's bits equal.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from xvendor_bits import _sha, inputs

TILE = ("pointwise_float32", "softmax_float32", "pointwise_float16", "softmax_float16",
        "row_sum_16384_float32", "maxpool3x3_s2_float32")
LINEAR = ("linear_1024_float16", "linear_1024_bfloat16", "linear_1024_tf32")


def run(path: str) -> dict:
    import torch
    from truestar import kernel as K
    from truestar.kernel import tcexact
    from truestar.kernel.rocm_cases import cases

    out = {"gpu": "cpu definition", "torch": torch.__version__, "cases": {}}
    for name, k, shapes, kw in cases():
        if name not in TILE + LINEAR:
            continue
        t0 = time.time()
        dts = {b.name: getattr(torch, b.dtype) for b in k.inputs}
        xs = inputs(k, shapes)
        rec = {"inputs": _sha([xs[n] for n in sorted(xs)])}
        if name in TILE:
            fn = K.compile(k, "cpu", deterministic=True, math="round_once", order_free=True, tune=False)
            y = fn(**xs)
            if not isinstance(y, dict):
                y = {k.outputs[0].name: y}
            ys = [y[o] for o in sorted(y)]
            how = "numba backend"
        else:
            x = xs["x"].float().numpy()
            w = xs["w"].float().numpy()
            b = xs["b"].float().numpy()
            acc = tcexact.emulate_matmul(x, np.ascontiguousarray(w.T), tcexact.PORTABLE_BK,
                                         tf32=bool(kw.get("allow_tf32")))
            r = np.maximum((acc + b[None, :]).astype(np.float32), np.float32(0.0))
            ys = [torch.from_numpy(r).to(dts["x"])]
            how = "tcexact.emulate_matmul"
        rec["same_bits"] = {"sha": _sha(ys), "how": how, "seconds": round(time.time() - t0, 1)}
        out["cases"][name] = rec
        print(name, rec, flush=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    sim = run(argv[0])
    for p in argv[1:]:
        g = json.load(open(p))
        eq = [n for n, r in sim["cases"].items() if n in g["cases"]
              and g["cases"][n].get("inputs") == r["inputs"]
              and g["cases"][n].get("same_bits", {}).get("sha") == r["same_bits"]["sha"]]
        print(f"{g['gpu']}: {len(eq)} of {len(sim['cases'])} equal the CPU definition: {', '.join(eq)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
