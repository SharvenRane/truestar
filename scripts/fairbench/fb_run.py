"""Run the fair benchmark matrix, one process per (workload, config, tool, phase), never two at once.

    python fb_run.py --out OUT_DIR [--only mlp,tel] [--tools truestar] [--python PYTHON]

The torch side runs under ``--python`` (default: the TRUESTAR_BENCH_PYTHON environment variable,
else this interpreter); the JAX and TensorFlow side runs in the WSL venv named in wsl_run.sh.

Before every process the GPU must be idle (no foreign compute process, utilization <= 10% for 3
s). Each tool gets its own fresh cache directories (Truestar, Triton, Inductor, JAX, XLA) for the
``cold`` phase; the ``warm`` phase is a second process on those same directories, timing compile
and first call only. A finished raw JSON is never rerun (delete it to rerun).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fb_common as C  # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))
TS_PY = os.environ.get("TRUESTAR_BENCH_PYTHON", sys.executable)
WSL_SCRIPT = "/mnt/" + HERE[0].lower() + HERE[2:].replace("\\", "/") + "/wsl_run.sh"

TORCH_TOOLS = {
    "mlp": ["eager", "eager_graph", "compile_default", "compile_maxat", "truestar", "truestar_graph"],
    "tel": ["eager", "eager_graph", "compile_default", "compile_maxat", "truestar", "truestar_graph"],
    "resnet18": ["eager", "eager_graph", "compile_default", "compile_maxat", "truestar", "truestar_graph"],
    "decode": ["eager", "eager_graph", "compile_default", "compile_maxat", "truestar", "truestar_graph"],
    "kvattn": ["sdpa_efficient", "sdpa_cudnn", "sdpa_math", "sdpa_flash", "compile_maxat", "truestar",
               "truestar_kvq_int8"],
    "matmul": ["eager", "compile_default", "compile_maxat", "truestar"],
    "attn": ["sdpa_efficient", "sdpa_cudnn", "sdpa_math", "sdpa_flash", "flex_default", "flex_maxat",
             "compile_maxat", "truestar"],
}
WSL_TOOLS = {"mlp": ["jax_jit", "tf_xla"], "tel": ["jax_jit", "tf_xla"], "resnet18": ["jax_jit", "tf_xla"],
             "decode": ["jax_jit", "tf_xla"], "kvattn": ["jax_jit", "jax_cudnn", "tf_xla"],
             "matmul": ["jax_jit", "tf_xla"], "attn": ["jax_jit", "jax_cudnn", "tf_xla"]}
AMP_TOOLS = ["eager_amp", "compile_maxat_amp", "truestar_amp"]
MIN_FREE_GB = 4.0     # host RAM floor: a process is stopped (and the row marked) below it
NO_WARM = ("eager", "eager_graph", "sdpa_efficient", "sdpa_cudnn", "sdpa_math", "sdpa_flash", "truestar_kvq_int8")


def run_watched(cmd, env, errf, timeout, logf):
    """subprocess.run with a host memory floor: polls available RAM every 2 s and kills the process
    tree if it drops under MIN_FREE_GB. Returns (returncode, lowest free GB if stopped else None)."""
    import psutil
    p = subprocess.Popen(cmd, env=env, stdout=errf, stderr=subprocess.STDOUT)
    t0, lowest = time.time(), 1e9
    while p.poll() is None:
        free = psutil.virtual_memory().available / 2 ** 30
        lowest = min(lowest, free)
        if free < MIN_FREE_GB:
            logf(f"[mem guard] host free RAM {free:.1f} GB < {MIN_FREE_GB} GB: stopping pid {p.pid}")
            try:
                for ch in psutil.Process(p.pid).children(recursive=True):
                    ch.kill()
            except Exception:   # noqa: BLE001
                pass
            p.kill()
            p.wait()
            return p.returncode, free
        if time.time() - t0 > timeout:
            p.kill()
            p.wait()
            raise subprocess.TimeoutExpired(cmd, timeout)
        time.sleep(2)
    if time.time() - t0 > 60:
        logf(f"[mem guard] lowest host free RAM during the process: {lowest:.1f} GB")
    return p.returncode, None


def to_wsl(p):
    p = os.path.abspath(p).replace("\\", "/")
    return "/mnt/" + p[0].lower() + p[2:]


def log(msg, path):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(path, "a") as f:
        f.write(line + "\n")


def configs():
    import importlib.util
    spec = importlib.util.spec_from_file_location("fb_models_cfg", os.path.join(HERE, "fb_models.py"))
    src = open(os.path.join(HERE, "fb_models.py")).read()
    start = src.index("CONFIGS = {")
    end = src.index("\n}\n", start) + 3
    ns = {}
    exec(src[start:end], ns)      # only the CONFIGS literal: no torch import in the orchestrator
    del spec
    return list(ns["CONFIGS"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", default=None, help="interpreter for the torch side (default: "
                                                   "TRUESTAR_BENCH_PYTHON, else this one)")
    ap.add_argument("--only", default="")
    ap.add_argument("--cfgs", default="")
    ap.add_argument("--tools", default="")
    ap.add_argument("--timeout", type=int, default=2700)
    ap.add_argument("--rounds", type=int, default=C.ROUNDS)
    ap.add_argument("--calls", type=int, default=C.CALLS)
    ap.add_argument("--no-warm", action="store_true")
    ap.add_argument("--skip", default="", help="comma separated workload__cfg__tool keys not to run")
    ap.add_argument("--diag", action="store_true",
                    help="only the diagnostic rows: Truestar train steps with TRUESTAR_VERIFY=off (not user mode)")
    a = ap.parse_args()
    global TS_PY
    TS_PY = a.python or TS_PY
    raw = os.path.join(a.out, "raw")
    data = os.environ.get("FB_DATA") or os.path.join(a.out, "data")
    caches = os.path.join(a.out, "_caches")
    os.makedirs(raw, exist_ok=True)
    logp = os.path.join(a.out, "run_log.txt")
    only = [x for x in a.only.split(",") if x]
    cfgs = [x for x in a.cfgs.split(",") if x]
    want = [x for x in a.tools.split(",") if x]
    for (w, c) in configs():
        if (only and w not in only) or (cfgs and c not in cfgs):
            continue
        tools = TORCH_TOOLS[w] + WSL_TOOLS[w]
        if c == "train_fp32":
            tools = tools + AMP_TOOLS          # bf16 mixed precision rows (AdamW config only)
        if a.diag:
            tools = ["truestar_verifyoff"] if c.startswith("train") else []
        for tool in tools:
            if want and tool not in want:
                continue
            for phase in ("cold", "warm"):
                if phase == "warm" and (tool in NO_WARM or a.no_warm or a.diag):
                    continue
                key = f"{w}__{c}__{tool}"
                if key in a.skip.split(","):
                    continue
                out = os.path.join(raw, f"{key}__{phase}.json")
                if os.path.exists(out):
                    continue
                if phase == "warm":
                    cold = os.path.join(raw, f"{key}__cold.json")
                    if not os.path.exists(cold) or json.load(open(cold)).get("error"):
                        continue
                wsl = tool.startswith(("jax", "tf_"))
                cdir = os.path.join(caches, key)
                wcache = f"/root/fb_cache/{key}"
                if phase == "cold":
                    shutil.rmtree(cdir, ignore_errors=True)
                    if wsl:
                        subprocess.run(["wsl", "-d", "Ubuntu", "--", "rm", "-rf", wcache])
                os.makedirs(cdir, exist_ok=True)
                gate = C.wait_idle(log=lambda m: log(m, logp))
                if wsl:
                    fw = "jax" if tool.startswith("jax") else "tf"
                    tol = ",".join(str(t["pid"]) for t in gate["tolerated"])
                    cmd = ["wsl", "-d", "Ubuntu", "--", "env", f"FB_TOLERATE={tol}", f"JAX_COMPILATION_CACHE_DIR={wcache}/jax",
                           f"TF_XLA_FLAGS=--tf_xla_persistent_cache_directory={wcache}/tfxla",
                           f"FB_NO_GATE={os.environ.get('FB_NO_GATE', '')}", "bash", WSL_SCRIPT, fw, "--workload", w, "--cfg", c, "--tool", tool, "--phase", phase,
                           "--data", to_wsl(data), "--out", to_wsl(out),
                           "--rounds", str(a.rounds), "--calls", str(a.calls)]
                    env = dict(os.environ)
                else:
                    cmd = [TS_PY, os.path.join(HERE, "fb_torch.py"), "--workload", w, "--cfg", c, "--tool", tool,
                           "--phase", phase, "--data", data, "--out", out,
                           "--rounds", str(a.rounds), "--calls", str(a.calls)]
                    env = dict(os.environ)
                    env.pop("TRUESTAR_VERIFY", None)          # as shipped: verify the first call
                    if tool == "truestar_verifyoff":
                        env["TRUESTAR_VERIFY"] = "off"        # diagnostic rows only, labelled as such
                    env.pop("TRUESTAR_VERIFY_DEVICE", None)
                    env["PYTHONPATH"] = os.path.join(REPO, "src")
                    env["TRUESTAR_CACHE_DIR"] = os.path.join(cdir, "truestar")
                    env["TRITON_CACHE_DIR"] = os.path.join(cdir, "triton")
                    env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(cdir, "inductor")
                    env["FB_TOLERATE"] = ",".join(str(t["pid"]) for t in gate["tolerated"])
                log(f"start {key} {phase} (idle gate waited {gate['waited_s']} s)", logp)
                t0 = time.time()
                errf = open(os.path.join(raw, f"{key}__{phase}.stderr.txt"), "w")
                try:
                    rc, low = run_watched(cmd, env, errf, a.timeout, lambda m: log(m, logp))
                    if low is not None:
                        rc = f"stopped: host free RAM {low:.1f} GB < {MIN_FREE_GB} GB"
                except subprocess.TimeoutExpired:
                    rc = "timeout"
                    if wsl:
                        subprocess.run(["wsl", "-d", "Ubuntu", "--", "pkill", "-f", f"--tool {tool}"])
                errf.close()
                if not os.path.exists(out):
                    C.write_json(out, {"workload": w, "cfg": c, "tool": tool, "phase": phase,
                                       "error": f"process ended without a result (rc {rc})"})
                r = json.load(open(out))
                r["idle_gate"] = gate
                r["process_wall_s"] = time.time() - t0
                C.write_json(out, r)
                med = r.get("timing", {}).get("wall_ms", {}).get("median")
                log(f"done  {key} {phase} rc={rc} {time.time() - t0:.0f} s "
                    f"{'ERROR ' + r['error'][:160] if r.get('error') else ''} median_ms={med}", logp)


if __name__ == "__main__":
    main()
