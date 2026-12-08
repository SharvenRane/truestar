"""Cross vendor bits of the kernel case matrix on a TPU (or any JAX device), arm same_bits.

    python scripts/tpu_xvendor_bits.py run out.json [case ...]      # on the TPU VM or Kaggle TPU
    python scripts/xvendor_bits.py compare docs/cross_chip/xvendor_rtx5060.json out.json

Same cases, inputs (portable draws, input hashes recorded) and output hashes as
scripts/xvendor_bits.py, computed by truestar.tpu.same_bits on JAX's default device. Per case:
sha of the output, error against float64 (max abs over max abs), run to run equality (a second
call from the same compiled program), seconds. The file has the GPU file's layout, so
`xvendor_bits.py compare` reads it.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from xvendor_bits import _sha, inputs  # noqa: E402


def _err64(k, xs_cpu, y_bits, dtype):
    import torch
    from truestar.kernel import reference
    ref = reference.run_reference_torch(k, xs_cpu, torch.device("cpu"))
    want = ref[k.outputs[0].name].double()
    tdt = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    raw = torch.from_numpy(y_bits.view(np.int32 if dtype == "float32" else np.int16).copy())
    y = raw.view(tdt).double().reshape(want.shape)
    return ((y - want).abs().max() / want.abs().max().clamp_min(1e-6)).item()


def run(path: str, only=None, err=True) -> dict:
    import jax
    import torch
    from truestar.kernel.rocm_cases import cases
    from truestar.tpu import same_bits as SB

    dev = jax.devices()[0]
    out = {"gpu": f"{dev.platform}:{getattr(dev, 'device_kind', '?')}", "torch": torch.__version__,
           "jax": jax.__version__, "backend": "truestar.tpu.same_bits", "cases": {}}
    from truestar import toolchain
    out["toolchain"] = toolchain.versions()     # jaxlib and the JAX plugins too (roadmap 04-34)
    for name, k, shapes, kw in cases():
        if only and name not in only:
            continue
        xs_cpu = inputs(k, shapes)
        rec = {"inputs": _sha([xs_cpu[n] for n in sorted(xs_cpu)])}
        if name not in SB.CASES:
            rec["same_bits"] = {"error": "not implemented on the TPU backend"}
            out["cases"][name] = rec
            continue
        dt = SB.DTYPE[name]
        try:
            xs = {n: SB.bits_in(v, dt) for n, v in xs_cpu.items()}
            t0 = time.time()
            y = SB.run_case(name, xs)
            t1 = time.time()
            y2 = SB.run_case(name, xs)
            t2 = time.time()
            ty = torch.from_numpy(y.view(np.int32 if dt == "float32" else np.int16).copy())
            r = {"sha": _sha([ty]), "run_to_run": bool(np.array_equal(y, y2)),
                 "seconds_first": round(t1 - t0, 2), "seconds_second": round(t2 - t1, 2)}
            if err:
                r["err64"] = _err64(k, xs_cpu, y, dt)
            rec["same_bits"] = r
        except Exception as e:
            rec["same_bits"] = {"error": f"{type(e).__name__}: {str(e)[:400]}"}
            traceback.print_exc()
        out["cases"][name] = rec
        print(name, json.dumps(rec["same_bits"]), flush=True)
        with open(path, "w") as fh:
            json.dump(out, fh, indent=1)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def main(argv):
    if argv[:1] == ["run"]:
        run(argv[1], set(argv[2:]) or None)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
