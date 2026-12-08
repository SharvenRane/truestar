"""Record the hashes `truestar selftest` ships with this version (src/truestar/selftest/expected.json).

    PYTHONPATH=src python scripts/selftest_expected.py            # run the CPU cases, write the file
    PYTHONPATH=src python scripts/selftest_expected.py --check    # exit 1 when a recorded hash differs

Run it on the release machine after any change of a case or of the bits of an op the cases use; the
diff of expected.json is then reviewed with the change. `--device cuda` writes the "cuda:float32" slot
and also records the GPU, its capability, the driver, the CUDA runtime and Triton.
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    import truestar
    from truestar.selftest import EXPECTED_PATH, load_expected, run

    doc = run(device=a.device, expected={"cases": {}})
    bad = [c for c in doc["cases"] if c["status"] != "pass"]
    if bad:
        for c in bad:
            print(f"{c['name']}: {c['code']} {c.get('error')}", file=sys.stderr)
        return 1
    got = {c["name"]: c["sha256"] for c in doc["cases"]}
    old = load_expected()
    slot = f"{a.device}:{doc['dtype']}"
    if a.check:
        want = (old.get("cases") or {}).get(slot, {})
        diff = sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))
        for k in diff:
            print(f"{slot} {k}: recorded {want.get(k)}, now {got.get(k)}")
        return 1 if diff else 0
    cases = dict(old.get("cases") or {})
    cases[slot] = dict(sorted(got.items()))
    env = doc["environment"]
    keys = ("platform", "cpu", "python", "torch", "numpy", "numba", "llvmlite")
    if a.device == "cuda":      # the GPU stack the cuda hashes are the bits of
        keys += ("gpu", "capability", "driver", "cuda_runtime", "triton")
    out = {"truestar": truestar.__version__, "cases": cases,
           "recorded_on": {slot: {k: env.get(k) for k in keys}}}
    if old.get("recorded_on"):
        out["recorded_on"] = {**old["recorded_on"], **out["recorded_on"]}
    EXPECTED_PATH.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {EXPECTED_PATH.name}: {len(got)} {slot} hashes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
