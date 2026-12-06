"""One command for a paid accelerator day: every Truestar proof for that chip, in value order,
inside a wall clock budget, then one archive to copy home (docs/HARDWARE_DAYS.md).

    PYTHONPATH=src python scripts/hwday.py --platform cuda --budget-min 50 --out hw-h100
    PYTHONPATH=src python scripts/hwday.py --platform rocm --budget-min 50 --out hw-mi300x
    PYTHONPATH=src python scripts/hwday.py --platform metal --budget-min 240 --out hw-m2    # EC2 Mac
    PYTHONPATH=src python scripts/hwday.py --platform arm --budget-min 40 --out hw-graviton  # ARM CPU
    PYTHONPATH=src python scripts/hwday.py --platform cuda --plan          # print the steps only

Each step runs as its own process with a timeout of min(its own cap, budget left). A step whose
expected minutes no longer fit the budget is skipped and recorded as skipped, so the machine is
never left running past the budget by this script. Results: <out>/hwday.json (every step: command,
exit code, seconds, last lines) and <out>.tar.gz. The script never starts, stops or bills a
machine: stopping or destroying it after the copy is the operator's step (printed at the end).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (name, platforms, expected minutes, cap minutes, argv with {out} and {py}); value order: the
# cross vendor bits first (the claim no rival makes), then the day one row, then breadth.
STEPS = [
    ("env", ("cuda", "rocm"), 1, 3, ["{py}", "-c",
        "import torch,platform;print(platform.platform(),torch.__version__,getattr(torch.version,'hip',None),"
        "torch.version.cuda,torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0))"]),
    ("smi", ("cuda",), 1, 2, ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit",
                              "--format=csv"]),
    ("smi", ("rocm",), 1, 2, ["rocm-smi", "--showproductname", "--showdriverversion"]),
    ("xvendor_bits", ("cuda", "rocm"), 6, 20, ["{py}", "scripts/xvendor_bits.py", "run", "{out}/xvendor.json"]),
    ("xvendor_vs_5060", ("cuda", "rocm"), 1, 2, ["{py}", "scripts/xvendor_bits.py", "compare",
                                                  "docs/cross_chip/xvendor_rtx5060.json", "{out}/xvendor.json"]),
    ("xvendor_vs_780m", ("cuda", "rocm"), 1, 2, ["{py}", "scripts/xvendor_bits.py", "compare",
                                                  "docs/cross_chip/xvendor_radeon780m.json", "{out}/xvendor.json"]),
    ("xvendor_programs", ("cuda", "rocm"), 5, 15, ["{py}", "scripts/xvendor_programs.py", "run",
                                                    "{out}/xvendor_programs.json"]),
    ("dayone", ("cuda", "rocm"), 15, 30, ["{py}", "scripts/dayone.py", "--platform", "{platform}",
                                           "--out", "{out}/dayone"]),
    ("fingerprint", ("cuda", "rocm"), 3, 10, ["{py}", "-m", "truestar", "fingerprint", "--json", "{out}/fp.json"]),
    ("rocm_validate", ("rocm",), 25, 45, ["{py}", "scripts/rocm_validate.py", "--out", "{out}/rocm", "--quick"]),
    ("fp8train", ("cuda",), 8, 20, ["{py}", "scripts/bench_fp8train.py", "--out", "{out}/fp8train.json"]),
    ("fp4train", ("cuda", "rocm"), 10, 20, ["{py}", "scripts/fp4_recipe.py", "--out", "{out}/fp4train.json"]),
    # Apple (EC2 Mac or any Apple silicon Mac) and ARM CPUs (Graviton): the same 19 case proof through
    # the integer JAX path on the CPU, Truestar's Metal kernels for the cases Metal has, the day one row
    ("env_mac", ("metal",), 1, 2, ["sh", "-c", "sw_vers; sysctl -n machdep.cpu.brand_string hw.memsize; "
                                    "system_profiler SPDisplaysDataType | head -20"]),
    ("env_arm", ("arm",), 1, 2, ["sh", "-c", "uname -a; lscpu | head -20; nproc"]),
    ("samebits_cpu", ("metal", "arm"), 25, 60, ["{py}", "scripts/tpu_xvendor_bits.py", "run",
                                                 "{out}/xvendor_jax_cpu.json"]),
    ("samebits_cpu_vs_5060", ("metal", "arm"), 1, 2, ["{py}", "scripts/xvendor_bits.py", "compare",
                                                       "docs/cross_chip/xvendor_rtx5060.json",
                                                       "{out}/xvendor_jax_cpu.json"]),
    ("xvendor_metal", ("metal",), 6, 20, ["{py}", "scripts/xvendor_bits.py", "run", "{out}/xvendor_metal.json",
                                           "--backend", "metal"]),
    ("xvendor_metal_vs_5060", ("metal",), 1, 2, ["{py}", "scripts/xvendor_bits.py", "compare",
                                                  "docs/cross_chip/xvendor_rtx5060.json", "{out}/xvendor_metal.json"]),
    ("xvendor_cpu_definition", ("arm",), 10, 30, ["{py}", "scripts/xvendor_sim.py", "{out}/xvendor_sim.json",
                                                   "docs/cross_chip/xvendor_rtx5060.json"]),
    ("dayone_metal", ("metal",), 15, 30, ["{py}", "scripts/dayone.py", "--platform", "metal", "--out", "{out}/dayone"]),
    ("dayone_cpu", ("arm",), 10, 30, ["{py}", "scripts/dayone.py", "--platform", "cpu", "--out", "{out}/dayone"]),
    ("metal_e2e", ("metal",), 10, 30, ["{py}", "scripts/metal_e2e.py"]),
    ("fingerprint_cpu", ("metal", "arm"), 3, 10, ["{py}", "-m", "truestar", "fingerprint", "--json", "{out}/fp.json"]),
    ("metal_tests", ("metal",), 40, 90, ["{py}", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rf",
                                          "tests/test_metal.py", "tests/test_roundonce.py", "tests/test_ordersum.py"]),
    ("cpu_bit_tests", ("arm",), 20, 45, ["{py}", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rf",
                                          "tests/test_tpu_ieeeint.py", "tests/test_xvendor.py",
                                          "tests/test_roundonce.py", "tests/test_ordersum.py", "tests/test_tcexact.py"]),
    ("gpu_tests", ("cuda", "rocm"), 60, 90, ["{py}", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-x",
                                              "-k", "cuda or gpu", "tests/test_xvendor.py", "tests/test_tcexact.py",
                                              "tests/test_roundonce.py", "tests/test_ordersum.py"]),
]


def plan(platform: str):
    return [s for s in STEPS if platform in s[1]]


def _argv(argv, out, platform):
    return [a.format(py=sys.executable, out=out, platform=platform) for a in argv]


def run(platform: str, budget_min: float, out: str) -> dict:
    os.makedirs(out, exist_ok=True)
    t_end = time.time() + budget_min * 60
    rec = {"platform": platform, "budget_min": budget_min, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "steps": []}
    try:
        rec["commit"] = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True,
                                       text=True).stdout.strip()
    except Exception:
        rec["commit"] = None
    env = dict(os.environ, PYTHONPATH=os.path.join(HERE, "src"))
    for name, _, expect, cap, argv in plan(platform):
        left = (t_end - time.time()) / 60
        row = {"step": name, "cmd": " ".join(_argv(argv, out, platform))}
        script = next((a for a in argv if a.startswith("scripts/")), None)
        if script and not os.path.exists(os.path.join(HERE, script)):
            row["skipped"] = f"{script} not in this checkout"
        elif expect > left:
            row["skipped"] = f"needs ~{expect} min, {left:.1f} min of budget left"
        else:
            t0 = time.time()
            log = os.path.join(out, f"{name}.log")
            with open(log, "w") as fh:
                try:
                    row["exit"] = subprocess.run(_argv(argv, out, platform), stdout=fh, stderr=subprocess.STDOUT,
                                                 cwd=HERE, env=env, timeout=60 * min(cap, left)).returncode
                except subprocess.TimeoutExpired:
                    row["exit"] = "timeout"
                except FileNotFoundError as e:
                    row["exit"] = f"not found: {e.filename}"
            row["seconds"] = round(time.time() - t0, 1)
            with open(log, errors="replace") as fh:
                row["tail"] = fh.read()[-1500:]
        rec["steps"].append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "tail"}), flush=True)
        with open(os.path.join(out, "hwday.json"), "w") as fh:
            json.dump(rec, fh, indent=1)
    rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(out, "hwday.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    with tarfile.open(out.rstrip("/\\") + ".tar.gz", "w:gz") as t:
        t.add(out, arcname=os.path.basename(out.rstrip("/\\")))
    print(f"\nDONE. Copy {out}.tar.gz home now, then STOP or DESTROY the machine "
          f"(a stopped instance with a disk, or a powered off droplet, still bills).")
    return rec


def machine_mismatch(platform: str) -> str:
    """Why this machine is not a `platform` machine, or "" when it is."""
    import platform as pf
    if platform == "metal":
        return "" if sys.platform == "darwin" and pf.machine() == "arm64" else "not an Apple silicon Mac"
    if platform == "arm":
        return "" if pf.machine().lower() in ("aarch64", "arm64") else f"not an ARM CPU ({pf.machine()})"
    tool = "nvidia-smi" if platform == "cuda" else "rocm-smi"
    return "" if shutil.which(tool) else f"no {tool}: not a {platform} machine"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hwday", description=__doc__.split("\n")[0])
    ap.add_argument("--platform", required=True, choices=("cuda", "rocm", "metal", "arm"))
    ap.add_argument("--budget-min", type=float, default=50.0)
    ap.add_argument("--out", default="hwday")
    ap.add_argument("--plan", action="store_true", help="print the steps and their expected minutes, run nothing")
    a = ap.parse_args(argv)
    if a.plan:
        tot = 0
        for name, _, expect, cap, args in plan(a.platform):
            tot += expect
            print(f"{name:18s} ~{expect:3d} min (cap {cap:3d})  {' '.join(_argv(args, a.out, a.platform))}")
        print(f"total expected ~{tot} min")
        return 0
    why = machine_mismatch(a.platform)
    if why:
        print(f"hwday: {why}")
        return 2
    rec = run(a.platform, a.budget_min, a.out)
    return 0 if all(s.get("exit", 0) == 0 for s in rec["steps"]) else 1


if __name__ == "__main__":
    sys.exit(main())
