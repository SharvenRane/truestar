"""Build the private Kaggle kernel that runs scripts/bench_gpt124m.py on one T4.

    python scripts/kaggle_gpt124m.py OUT_DIR --job timing [--slug truestar-gpt124m-timing]
    kaggle kernels push -p OUT_DIR
    kaggle kernels status OWNER/SLUG ; kaggle kernels output OWNER/SLUG -p DIR

The kernel embeds src/truestar and the benchmark script as an xz tarball, installs tiktoken (internet
on, for the GPT 2 tokenizer and the TinyStories download), pins the run to GPU 0 and leaves the JSON
results in /kaggle/working. Always private.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess
import tarfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

JOBS = {
    "timing": [["--phase", "timing", "--precision", "fp16", "--out", "/kaggle/working/timing_fp16.json"],
               ["--phase", "timing", "--precision", "fp32", "--out", "/kaggle/working/timing_fp32.json"]],
    "curve16": [["--phase", "curve", "--precision", "fp16", "--steps", "2000",
                 "--sides", "truestar,truestar,eager,eager,compile,autotune", "--out", "/kaggle/working/curve_fp16.json"]],
    "curve32": [["--phase", "curve", "--precision", "fp32", "--steps", "500",
                 "--sides", "truestar,truestar,eager,eager", "--out", "/kaggle/working/curve_fp32.json"]],
}

RUNNER = r'''
os.chdir("/kaggle/working/ts")
env = dict(os.environ, PYTHONPATH="src", TRUESTAR_GIT_COMMIT=COMMIT, PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES="0")
def sh(*a, timeout=None):
    print("$", " ".join(a), flush=True)
    try:
        code = subprocess.run(list(a), env=env, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        code = "timeout"
    print("EXIT", code, flush=True)
    return code
sh("nvidia-smi")
sh(sys.executable, "-m", "pip", "install", "-q", "tiktoken")
sh(sys.executable, "-c", "import torch, triton; print(torch.__version__, torch.version.cuda, triton.__version__, torch.cuda.get_device_name(0))")
for args in JOB:
    sh(sys.executable, "scripts/bench_gpt124m.py", "--tokens", "/kaggle/working/tinystories_gpt2.u16", *args, timeout=TIMEOUT)
sh("nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv")
import shutil
shutil.rmtree("/kaggle/working/ts", ignore_errors=True)
for fn in os.listdir("/kaggle/working"):
    if fn.startswith("tinystories_gpt2"):
        os.remove(os.path.join("/kaggle/working", fn))
'''


def build(out: str, owner: str, slug: str, job: str, timeout: int) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as tar:
        for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, "src", "truestar")):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for fn in filenames:
                if fn.endswith((".pyc", ".pyo")):
                    continue
                full = os.path.join(dirpath, fn)
                tar.add(full, arcname=os.path.relpath(full, ROOT).replace("\\", "/"))
        for rel in ("scripts/bench_gpt124m.py", "pyproject.toml"):
            tar.add(os.path.join(ROOT, rel), arcname=rel)
    blob = base64.b64encode(buf.getvalue()).decode("ascii")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    os.makedirs(out, exist_ok=True)
    code = (f"import base64, io, os, subprocess, sys, tarfile\nCOMMIT = {commit!r}\nJOB = {JOBS[job]!r}\n"
            f"TIMEOUT = {timeout}\n"
            "os.makedirs('/kaggle/working/ts', exist_ok=True)\n"
            f"tarfile.open(fileobj=io.BytesIO(base64.b64decode({blob!r})), mode='r:xz')"
            ".extractall('/kaggle/working/ts', filter='data')\n" + RUNNER)
    with open(os.path.join(out, f"{slug}.py"), "w", encoding="utf-8", newline="\n") as f:
        f.write(code)
    meta = {"id": f"{owner}/{slug}", "title": slug, "code_file": f"{slug}.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True, "keywords": ["gpu"], "dataset_sources": [], "kernel_sources": [],
            "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
    with open(os.path.join(out, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return commit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--job", required=True, choices=sorted(JOBS))
    ap.add_argument("--owner", default="sharvenrane")
    ap.add_argument("--slug", default=None)
    ap.add_argument("--timeout", type=int, default=4 * 3600, help="seconds per benchmark command")
    a = ap.parse_args()
    print(build(a.out, a.owner, a.slug or f"truestar-gpt124m-{a.job}", a.job, a.timeout))


if __name__ == "__main__":
    main()
