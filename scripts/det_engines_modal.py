"""vLLM and SGLang in their deterministic modes on a Modal L4, under a hard dollar cap (item 33).

    python scripts/det_engines_modal.py                 # dry run: the plan and its worst case cost
    python scripts/det_engines_modal.py --go            # run (only in the final locked bench pass)

What runs: `scripts/bench_determinism.py remote-engines --local`, one Modal L4 container per engine
(the pins and images of scripts/modal_serving.py), each engine mode in its own process (vLLM
default and VLLM_BATCH_INVARIANT=1 in bfloat16 and float32; SGLang default and
enable_deterministic_inference on the triton and flashinfer attention backends), plus Truestar and
eager PyTorch decode in the same container so every engine is compared with Truestar on the same
physical GPU. Workload: the `bench` preset of truestar serve, B = 1, 8, 32, 64 new tokens, 20 runs.
Output: results/det/decode_vllm.json and decode_sglang.json, and the tables on stdout.

The cap. The worst case cost is every container running to its timeout:
    engines x timeout_s x (L4 per second + cores x core per second + GiB x GiB per second)
with the prices below (modal.com/pricing, read 2026-11-30). The script refuses to start when that
bound, plus a margin for the image builds, exceeds --cap (default 30 dollars), and refuses without
--go. Modal stops each container at its timeout, so the bound holds even if a run hangs.
Credentials come from ~/.secrets/modal_token_{id,secret}.txt (never printed).
"""

from __future__ import annotations

import argparse
import datetime
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# modal.com/pricing, read 2026-11-30: NVIDIA L4 $0.000222/s, CPU $0.0000131 per physical core per
# second, memory $0.00000222 per GiB per second. Recheck before the run; pass --l4-per-s etc. if
# they changed.
L4_PER_S = 0.000222
CORE_PER_S = 0.0000131
GIB_PER_S = 0.00000222
BUILD_MARGIN_USD = 2.0  # image builds (CPU only), generous
NOT_BEFORE = datetime.date(2026, 12, 1)  # Modal budget opens Dec 1 (project decision 11-30)


def worst_case_usd(engines: int, timeout_s: int, cores: float, gib: float, l4=L4_PER_S,
                   core=CORE_PER_S, mem=GIB_PER_S) -> float:
    """Dollars if every container runs to its timeout, plus the build margin."""
    return engines * timeout_s * (l4 + cores * core + gib * mem) + BUILD_MARGIN_USD


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--go", action="store_true", help="really run (default: dry run)")
    ap.add_argument("--cap", type=float, default=30.0, help="hard cap in dollars (default 30)")
    ap.add_argument("--engines", default="vllm,sglang")
    ap.add_argument("--timeout", type=int, default=3000, help="seconds per container (default 3000)")
    ap.add_argument("--cpu", type=float, default=4.0)
    ap.add_argument("--memory-gib", type=float, default=16.0)
    ap.add_argument("--batches", default="1,8,32")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--l4-per-s", type=float, default=L4_PER_S)
    ap.add_argument("--core-per-s", type=float, default=CORE_PER_S)
    ap.add_argument("--gib-per-s", type=float, default=GIB_PER_S)
    a = ap.parse_args(argv)
    engines = [e for e in a.engines.split(",") if e]
    bound = worst_case_usd(len(engines), a.timeout, a.cpu, a.memory_gib, a.l4_per_s,
                           a.core_per_s, a.gib_per_s)
    cmd = [sys.executable, os.path.join(HERE, "bench_determinism.py"), "remote-engines",
           "--engines", ",".join(engines), "--local", "--batches", a.batches,
           "--reps", str(a.reps), "--timeout", str(a.timeout), "--cpu", str(a.cpu),
           "--memory-gib", str(a.memory_gib), "--out", os.path.join(ROOT, "results", "det")]
    print(f"plan: {len(engines)} Modal L4 container(s) ({', '.join(engines)}), {a.cpu:g} cores, "
          f"{a.memory_gib:g} GiB, timeout {a.timeout} s each")
    print(f"worst case cost ${bound:.2f} (cap ${a.cap:.2f})")
    print("command: " + " ".join(cmd))
    if bound > a.cap:
        print("REFUSED: the worst case exceeds the cap; lower --timeout or --engines")
        return 2
    if not a.go:
        print("dry run (pass --go in the final locked bench pass)")
        return 0
    if datetime.date.today() < NOT_BEFORE:
        print(f"REFUSED: the Modal budget opens {NOT_BEFORE}")
        return 2
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), PYTHONUTF8="1")
    return subprocess.call(cmd, cwd=ROOT, env=env)


if __name__ == "__main__":
    sys.exit(main())
