"""Modal entry for bench_gapinfer.py: installs torchvision, transformers and a JAX venv, then runs it.

    python D:/dev/truestar-research/tools/modal_gpu.py <worktree> --gpu L4 --script scripts/modal_gapinfer.py -- <bench args>
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def sh(cmd):
    print("+", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout[-2000:], p.stderr[-3000:], flush=True)
    return p.returncode


def main():
    args = sys.argv[1:]
    rows = args[args.index("--rows") + 1] if "--rows" in args else ""
    pkgs = ["torchvision==0.26.0"]
    if "--families" in args:
        pkgs.append(os.environ.get("GAP_TRANSFORMERS", "transformers"))
    sh([sys.executable, "-m", "pip", "install", "-q", *pkgs])
    if "jax" in rows.split(","):
        if not os.path.exists("/tmp/jv/bin/python"):
            sh([sys.executable, "-m", "venv", "/tmp/jv"])
            sh(["/tmp/jv/bin/pip", "install", "-q", "jax[cuda12]", "numpy"])
        args += ["--jax-python", "/tmp/jv/bin/python"]
    p = subprocess.run([sys.executable, os.path.join(HERE, "bench_gapinfer.py"), *args])
    sys.exit(p.returncode)


if __name__ == "__main__":
    main()
