"""One GPU container, every serving row: vLLM (bfloat16 and float32, its own process each), then
truestar serve and transformers generate (scripts/bench_serve_real.py --bench --hf), then the bench
preset with and without logprobs (scripts/bench_serve.py). Each stage runs in its own process one
after another on the same GPU; a stage that fails is reported and the rest still run.

    python scripts/bench_serve_compare.py [--reps 20] [--batches 1,8,32] [--prompt 128] [--new 128]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys


def stage(name, cmd):
    print(f"=== {name}: {' '.join(cmd)}", flush=True)
    p = subprocess.run([sys.executable] + cmd, capture_output=True, text=True)
    rows = [l for l in p.stdout.splitlines() if l.startswith("|") or l.startswith("bench preset")
            or "compile" in l or "warm up" in l or "load" in l]
    print("\n".join(rows), flush=True)
    js = None
    if "JSON_BEGIN" in p.stdout:
        js = json.loads(p.stdout.split("JSON_BEGIN")[1].split("JSON_END")[0])
    if p.returncode != 0:
        print(f"stage {name} FAILED (exit {p.returncode}):\n{p.stderr[-3000:]}", flush=True)
    return js


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", default="20")
    ap.add_argument("--batches", default="1,8,32")
    ap.add_argument("--prompt", default="128")
    ap.add_argument("--new", default="128")
    a = ap.parse_args()
    common = ["--batches", a.batches, "--prompt", a.prompt, "--new", a.new, "--reps", a.reps]
    out = {}
    for dt in ("bfloat16", "float32"):
        out[f"vllm_{dt}"] = stage(f"vllm {dt}", ["scripts/bench_serve_vllm.py", "--dtype", dt] + common)
    out["truestar_hf"] = stage("truestar + transformers", ["scripts/bench_serve_real.py", "--bench", "--hf"] + common)
    for flag in ([], ["--no-logprobs"]):
        out["bench_preset" + "".join(flag)] = stage(
            "bench preset " + (" ".join(flag) or "with logprobs"),
            ["scripts/bench_serve.py", "--skip-check", "--only-serve", "--rounds", a.reps] + flag)
    print("JSON_BEGIN")
    print(json.dumps(out, default=str))
    print("JSON_END")


if __name__ == "__main__":
    main()
