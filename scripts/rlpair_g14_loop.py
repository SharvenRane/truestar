"""The two vendor RL pair loop of row 04-30 (docs/RL_PAIR.md, "Two machines"; OWED_GPU.md, "RL rollout and
trainer across vendors"): every rollout written on one GPU is scored on the other, both directions.

    python scripts/rlpair_g14_loop.py --out DIR [--modes same_bits,policy,eager] [--dtypes float32,bfloat16]
        [--amd-python PATH] [--nv-python PATH] [--device cuda] [--steps 24] [--rows 8]

On the G14 it runs as the driver of tools/g14_pair_run.sh, which sets TS_AMD_PY (the ROCm venv, Radeon 780M)
and TS_NV_PY (the CUDA venv, RTX 5060); the two processes never run at the same time. For each dtype and
mode: AMD rollout, NVIDIA score, NVIDIA rollout, AMD score (`python -m truestar rlpair --rollout/--score
... --json`). Writes the 24 JSON files (plus the rollouts) into --out and rlpair_summary.json with one row per
direction, dtype and mode: exit code, logits and logprobs bitwise equal of tokens, kl_max, k1, the largest
absolute logprob difference.

Exit 0 when every same_bits score has exit code 0 and kl_max exactly 0.0 in both directions (the 04-30 done
criterion; the policy and eager arms are baselines and do not decide it), 1 otherwise, 2 when a step could
not run at all.
"""
import argparse
import json
import os
import subprocess
import sys
import time

SIDES = {"amd": "nv", "nv": "amd"}


def _run(py, args, log):
    t0 = time.time()
    p = subprocess.run([py, "-m", "truestar", "rlpair", *args], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": os.environ.get("PYTHONPATH", "src")})
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"$ {py} -m truestar rlpair {' '.join(args)}\n{p.stdout}{p.stderr}exit {p.returncode} "
                f"({time.time() - t0:.1f} s)\n\n")
    return p.returncode


def _field(d, *names):
    for n in names:
        if isinstance(d, dict) and n in d:
            return d[n]
    return None


def _find(d, key):
    """The first dict in a JSON tree that holds ``key`` (the agent document nests the score report)."""
    if isinstance(d, dict):
        if key in d:
            return d
        for v in d.values():
            r = _find(v, key)
            if r is not None:
                return r
    elif isinstance(d, list):
        for v in d:
            r = _find(v, key)
            if r is not None:
                return r
    return None


def row_of(score_json, direction, dtype, mode, rc):
    """One summary row from a score JSON (the agent document of `truestar rlpair --score`)."""
    try:
        with open(score_json, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {}
    res = _find(d, "kl_max") or {}
    return {"direction": direction, "dtype": dtype, "mode": mode, "exit_code": rc,
            "tokens": _field(res, "tokens"),
            "logits_bitwise_equal": _field(res, "logits_bitwise_equal"),
            "logprobs_bitwise_equal": _field(res, "logprobs_bitwise_equal"),
            "kl_max": _field(res, "kl_max"), "k1": _field(res, "k1"),
            "max_abs_logprob_diff": _field(res, "max_abs_logprob_diff")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="same_bits,policy,eager")
    ap.add_argument("--dtypes", default="float32,bfloat16")
    ap.add_argument("--amd-python", default=os.environ.get("TS_AMD_PY", ""))
    ap.add_argument("--nv-python", default=os.environ.get("TS_NV_PY", ""))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--rows", type=int, default=8)
    a = ap.parse_args(argv)
    py = {"amd": a.amd_python, "nv": a.nv_python}
    if not all(py.values()):
        print("need --amd-python and --nv-python (or TS_AMD_PY and TS_NV_PY from tools/g14_pair_run.sh)")
        return 2
    os.makedirs(a.out, exist_ok=True)
    log = os.path.join(a.out, "rlpair_loop.log")
    rows, broken = [], 0
    for dtype in [d for d in a.dtypes.split(",") if d]:
        for mode in [m for m in a.modes.split(",") if m]:
            for src in ("amd", "nv"):
                dst = SIDES[src]
                stem = os.path.join(a.out, f"{src}_{mode}_{dtype}")
                rc = _run(py[src], ["--rollout", stem + ".npz", "--device", a.device, "--mode", mode, "--dtype", dtype,
                                    "--steps", str(a.steps), "--rows", str(a.rows), "--json", stem + "_roll.json"], log)
                if rc != 0 or not os.path.exists(stem + ".npz"):
                    rows.append({"direction": f"{src}->{dst}", "dtype": dtype, "mode": mode,
                                 "exit_code": rc, "error": "rollout failed"})
                    broken += 1
                    continue
                rc = _run(py[dst], ["--score", stem + ".npz", "--device", a.device, "--json", stem + "_score.json"], log)
                rows.append(row_of(stem + "_score.json", f"{src}->{dst}", dtype, mode, rc))
                r = rows[-1]
                print(f"{r['direction']:8s} {dtype:9s} {mode:9s} exit {rc} kl_max {r['kl_max']} "
                      f"logprobs equal {r['logprobs_bitwise_equal']} of {r['tokens']}", flush=True)
    gate = [r for r in rows if r["mode"] == "same_bits"]
    ok = bool(gate) and all(r.get("exit_code") == 0 and r.get("kl_max") == 0.0 for r in gate)
    with open(os.path.join(a.out, "rlpair_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "same_bits_ok": ok, "device": a.device, "steps": a.steps, "rows_per_rollout": a.rows,
                   "amd_python": py["amd"], "nv_python": py["nv"]}, f, indent=1)
    print(f"same_bits both directions: {'PASS' if ok else 'FAIL'} ({len(gate)} scores); summary in "
          f"{os.path.join(a.out, 'rlpair_summary.json')}")
    if broken and not ok:
        return 2
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
