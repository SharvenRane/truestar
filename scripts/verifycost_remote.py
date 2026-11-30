"""Run scripts/verifycost_bench.py for several configs on a rented GPU (tools/modal_gpu.py --script),
installing torchvision first when the image lacks it.

    python scripts/verifycost_remote.py resnet18:32:adamw resnet18:32:sgd [--env K=V ...] [--max-rss-gb 40]
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    try:
        import torchvision  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torchvision==0.26.0", "psutil"], check=True)
    args = sys.argv[1:]
    env = dict(os.environ)
    rss = "40"
    cfgs = []
    while args:
        a = args.pop(0)
        if a == "--env":
            k, v = args.pop(0).split("=", 1)
            env[k] = v
        elif a == "--max-rss-gb":
            rss = args.pop(0)
        else:
            cfgs.append(a)
    for c in cfgs:
        model, batch, opt = c.split(":")
        cmd = [sys.executable, os.path.join(HERE, "verifycost_bench.py"), "--model", model, "--batch", batch,
               "--opt", opt, "--max-rss-gb", rss]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        rows = [l for l in p.stdout.splitlines() if l.startswith("ROW ")]
        print(rows[-1] if rows else f"ROW {{\"config\": \"{c}\", \"crashed\": {p.stderr.strip()[-600:]!r}}}", flush=True)


if __name__ == "__main__":
    main()
