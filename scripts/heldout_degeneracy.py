"""Task degeneracy (TS1302, `kernelcheck.task_degeneracy`) of every held out problem, reference only.

For each problem (ref.py) with a finished result in the given result folders, in its own process
on the CPU in float64: the problem's Model (seeded as `kernelcheck.load_pair` seeds it) and example
inputs, then the reference rerun on DEGENERACY_DRAWS keyed perturbations of the inputs and the
weights. A problem whose example inputs hold more than --max-elements elements is not run (float64
on the CPU) and is listed as too_large; a run over --timeout seconds is listed as timeout.

    python -I scripts/heldout_degeneracy.py DIR[,DIR...] --out results/heldout_runs/degeneracy.json
        [--timeout 180] [--max-elements 40000000]

The output maps each ref path to {"degenerate", "draws", "max_change"} or {"status": ...}; it is
the input of `heldout_summary.py --degeneracy`.
"""
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def one(ref_path, max_elements):
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import torch

    from truestar import kernelcheck as K

    mod = K._load(os.path.join(ROOT, ref_path), "ref")
    torch.manual_seed(0)
    inputs = mod.get_inputs()
    inputs = (inputs,) if isinstance(inputs, torch.Tensor) else tuple(inputs)
    n = sum(t.numel() for t in inputs if isinstance(t, torch.Tensor))
    if n > max_elements:
        return {"status": "too_large", "elements": n}
    if hasattr(mod, "reference"):
        ref = mod.reference
    else:
        init = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
        torch.manual_seed(0)
        ref = mod.Model(*init).eval()
    d = K.task_degeneracy(ref, inputs, torch.device("cpu"))
    return {"status": "rejected"} if d is None else d


def main(argv):
    if argv and argv[0] == "--one":
        print(json.dumps(one(argv[1], int(argv[2]))))
        return 0
    out = argv[argv.index("--out") + 1]
    timeout = int(argv[argv.index("--timeout") + 1]) if "--timeout" in argv else 180
    max_el = int(argv[argv.index("--max-elements") + 1]) if "--max-elements" in argv else 40_000_000
    refs = set()
    for d in argv[0].split(","):
        for p in glob.glob(os.path.join(d, "*.json")):
            r = json.load(open(p, encoding="utf-8"))
            if r.get("status") == "done":
                refs.add(r["ref"])
    res = json.load(open(out, encoding="utf-8")) if os.path.exists(out) else {}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    for i, ref in enumerate(sorted(refs)):
        if ref in res and res[ref].get("status") != "error":
            continue
        try:
            p = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--one", ref,
                                str(max_el)], capture_output=True, text=True, timeout=timeout,
                               env=env, cwd=ROOT)
            lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
            res[ref] = json.loads(lines[-1]) if lines else {"status": "error",
                                                            "error": p.stderr[-300:]}
        except subprocess.TimeoutExpired:
            res[ref] = {"status": "timeout"}
        print(f"{i + 1}/{len(refs)} {ref}: {res[ref]}", flush=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
