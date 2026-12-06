"""Entry point for hardware runs of the FP4 training recipe (scripts/fp4train_recipe.py).

    python scripts/fp4_recipe.py --out result.json [--steps 600] [--device auto|cpu|cuda]

Runs every row on the given device (auto: CUDA or ROCm when present, else the CPU), writes the
summary with "pass" and "failures" to --out, prints the loss table, and exits 0 on pass, 1 on a
failed condition. About 2 minutes on a CPU at 600 steps; a GPU runs the same float64 emulation.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)

import torch  # noqa: E402

import fp4train_recipe as R  # noqa: E402


def run(out: str, steps: int, device: str) -> int:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    res = R.main(steps, device)
    bad = R.failures(res)
    res["pass"], res["failures"] = not bad, bad
    if out:
        with open(out, "w") as f:
            json.dump(res, f)
    print("PASS" if not bad else "FAIL: " + "; ".join(bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    sys.exit(run(a.out, a.steps, a.device))
