"""Cross vendor bits of the kernel case matrix (kernel/rocm_cases.py) on this GPU.

    python scripts/xvendor_bits.py run out.json            # every case, arms det and same_bits
    python scripts/xvendor_bits.py run out.json --backend metal   # Apple GPU (MPS tensors)
    python scripts/xvendor_bits.py run-causal32 out.json [--backend metal]   # the causal float32 cases past 512 keys
    python scripts/xvendor_bits.py compare a.json b.json   # which cases have equal bits per arm

Arms:
* det: ``deterministic=True`` (the 2026-11-28 780M against 5070 Ti comparison, 6 of 19 equal).
* same_bits: ``deterministic=True, math="round_once", order_free=True,
  portable_tensor_cores=True`` (docs/CROSS_VENDOR.md): round once exp and sigmoid, order free row
  sums, exact integer tensor core blocks for float16, bfloat16 and TF32 dots, round once attention.

Inputs are portable draws (fingerprint.models.portable_normal: the same bits on every platform;
torch's seeded CPU randn gave other bits on the Linux CPU server for large tensors); their sha256 is
recorded so a comparison of other inputs is refused.
Per case and arm: sha256 of the outputs, the error against float64 (max abs over max abs), the
first call verification result, run to run equality and the launch configs.
"""

from __future__ import annotations

import hashlib
import json
import sys
import traceback

ARMS = {
    "det": dict(deterministic=True),
    "same_bits": dict(deterministic=True, math="round_once", order_free=True, portable_tensor_cores=True),
}


def _sha(ts) -> str:
    h = hashlib.sha256()
    for t in ts:
        h.update(t.contiguous().cpu().view(-1).view(__import__("torch").uint8).numpy().tobytes())
    return h.hexdigest()[:16]


def inputs(k, shapes) -> dict:
    """{name: CPU tensor} of a case: portable normal draws, stream i for the i-th input by name."""
    import torch
    from truestar.fingerprint.models import portable_normal
    dts = {b.name: getattr(torch, b.dtype) for b in k.inputs}
    return {n: portable_normal(0, i, tuple(shapes[n])).to(dts[n]) for i, n in enumerate(sorted(shapes))}


# backend -> (K.compile backend, torch device). Metal has round once math and order free sums but no
# portable tensor cores (TS1330), so its same_bits arm drops that option and is recorded as such.
BACKENDS = {"cuda": ("cuda", "cuda"), "metal": ("metal", "mps")}


def _arm_opts(arm: str, backend: str) -> dict:
    o = dict(ARMS[arm], deterministic=True)
    if backend == "metal":
        o.pop("portable_tensor_cores", None)
    return o


def run(path: str, only=None, backend: str = "cuda", extra: bool = False) -> dict:
    import torch
    from truestar import kernel as K
    from truestar.kernel import reference
    from truestar.kernel.rocm_cases import cases

    kb, dev = BACKENDS[backend]
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else f"{backend}:{__import__('platform').platform()}"
    out = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
           "gpu": gpu, "backend": backend, "cases": {}}
    try:
        import triton
        out["triton"] = triton.__version__
    except Exception as e:     # recorded, not fatal: the run then fails per case
        out["triton"] = repr(e)
    from truestar import toolchain
    out["toolchain"] = toolchain.versions()     # the full Triton build, HIP, JAX (04-34)
    from truestar.kernel.rocm_cases import causal_float32_cases
    for name, k, shapes, kw in (causal_float32_cases() if extra else cases()):
        if only and name not in only:
            continue
        xs_cpu = inputs(k, shapes)
        rec = {"inputs": _sha([xs_cpu[n] for n in sorted(xs_cpu)])}
        xs = {n: v.to(dev) for n, v in xs_cpu.items()}
        # MPS has no float64: the reference of a Metal run is computed on the CPU copies
        ref = (reference.run_reference_torch(k, xs_cpu, torch.device("cpu")) if dev == "mps"
               else reference.run_reference_torch(k, xs, xs[next(iter(xs))].device))
        for arm, opts in ARMS.items():
            try:
                fn = K.compile(k, kb, allow_tf32=kw.get("allow_tf32", False), tune=False,
                               **_arm_opts(arm, backend))
                y, y2 = fn(**xs), fn(**xs)
                if not isinstance(y, dict):
                    y, y2 = {k.outputs[0].name: y}, {k.outputs[0].name: y2}
                err = 0.0
                for o in sorted(y):
                    want = ref[o].cpu().double()
                    err = max(err, ((y[o].cpu().double() - want).abs().max()
                                    / want.abs().max().clamp_min(1e-6)).item())
                rec[arm] = {"sha": _sha([y[o] for o in sorted(y)]), "err64": err,
                            "options": _arm_opts(arm, backend),
                            "run_to_run": all(torch.equal(y[o], y2[o]) for o in y),
                            "configs": [str(c) for c in fn.launch_configs()]}
            except Exception as e:
                rec[arm] = {"error": f"{type(e).__name__}: {str(e)[:400]}"}
                traceback.print_exc()
        out["cases"][name] = rec
        print(name, json.dumps({a: {k_: v for k_, v in r.items() if k_ != "configs"}
                                for a, r in rec.items() if a != "inputs"}), flush=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def compare(a: dict, b: dict) -> dict:
    """{arm: [names with equal bits]} over the cases both files ran with the same inputs."""
    res = {}
    names = [n for n in a["cases"] if n in b["cases"]]
    same_in = [n for n in names if a["cases"][n].get("inputs") == b["cases"][n].get("inputs")]
    for arm in ARMS:
        res[arm] = [n for n in same_in if a["cases"][n].get(arm, {}).get("sha")
                    and a["cases"][n][arm]["sha"] == b["cases"][n].get(arm, {}).get("sha")]
    res["cases"] = len(names)
    res["other_inputs"] = [n for n in names if n not in same_in]
    return res


def main(argv):
    if argv[:1] in (["run"], ["run-causal32"]):
        rest = list(argv[2:])
        backend = "cuda"
        if "--backend" in rest:
            i = rest.index("--backend")
            backend = rest[i + 1]
            del rest[i:i + 2]
        run(argv[1], set(rest) or None, backend, extra=argv[0] == "run-causal32")
        return 0
    if argv[:1] == ["compare"]:
        a, b = (json.load(open(p)) for p in argv[1:3])
        print(a["gpu"], a["torch"], "|", b["gpu"], b["torch"])
        ta, tb = a.get("toolchain") or {}, b.get("toolchain") or {}
        print("Triton builds:", ta.get("triton") or a.get("triton"), "|", tb.get("triton") or b.get("triton"))
        if a.get("triton") != b.get("triton"):
            # docs/CROSS_VENDOR.md states the claim for one Triton version on both sides (each
            # vendor has its own wheel of it, so the builds differ by name)
            print("WARNING: other Triton versions on the two sides (an unequal row is not a vendor finding)")
        r = compare(a, b)
        for arm in ARMS:
            print(f"{arm}: {len(r[arm])} of {r['cases']} bitwise equal")
        for n in a["cases"]:
            if n not in b["cases"]:
                continue
            row = []
            for arm in ARMS:
                x, y = a["cases"][n].get(arm, {}), b["cases"][n].get(arm, {})
                row.append(f"{arm} {'EQ' if n in r[arm] else 'ne'} {x.get('sha', x.get('error', '?'))[:16]} "
                           f"{y.get('sha', y.get('error', '?'))[:16]} err {x.get('err64', float('nan')):.2e}"
                           f"/{y.get('err64', float('nan')):.2e}")
            print(f"{n:32s} " + " | ".join(row))
        if r["other_inputs"]:
            print("other inputs (not compared):", ", ".join(r["other_inputs"]))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
