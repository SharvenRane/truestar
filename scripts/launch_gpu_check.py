"""``truestar launch`` on GPU ranks (NCCL, the compiled CUDA executor): an uninterrupted two rank job,
the same job with a crash of rank 1 at step 3 and a restart from the last replica checkpoint, and an
elastic restart on one GPU with accumulate 2. Each must end bitwise equal to the uninterrupted job.

    PYTHONPATH=src python scripts/launch_gpu_check.py --out launch_gpu.json
    # several machines (the day credits land): the same line on every node, a shared --dir
    PYTHONPATH=src python scripts/launch_gpu_check.py --nproc 8 --nnodes 2 --node-rank 0 --master 10.0.0.1:29515 --dir /shared/launch_check

Over several nodes the checkpoint folder must be on a filesystem every node reads (load_replicas
reads every replica's part), the elastic run is left out (only a single node can change its rank
count), and node 0 compares the final states.
"""

import argparse
import json
import os
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
JOB = os.path.join(os.path.dirname(HERE), "tests", "launch_job.py")


class _Keep:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        os.makedirs(self.path, exist_ok=True)
        return self.path

    def __exit__(self, *exc):
        return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="launch_gpu_check.json")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--nproc", type=int, default=2, help="GPU ranks on this node")
    ap.add_argument("--nnodes", type=int, default=1)
    ap.add_argument("--node-rank", type=int, default=0)
    ap.add_argument("--master", help="rank 0's host:port (several nodes)")
    ap.add_argument("--dir", help="checkpoint folder root, shared by every node (default: a temporary folder)")
    a = ap.parse_args(argv)
    from truestar.parallel import launch as L
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(os.path.dirname(HERE), "src") + os.pathsep + env.get("PYTHONPATH", "")
    rep = {"gpus": torch.cuda.device_count(), "gpu": torch.cuda.get_device_name(0)}
    finals = {}
    world = a.nproc * a.nnodes
    with (tempfile.TemporaryDirectory() if a.dir is None else _Keep(a.dir)) as d:
        base = ["--base-world", str(world)]
        runs = {"whole": dict(extra=base, nproc=a.nproc),
                "restart": dict(extra=base + ["--crash-at", "3"], nproc=a.nproc, max_restarts=1)}
        if a.nnodes == 1:
            runs["elastic"] = dict(extra=base + ["--crash-at", "3"], nproc=a.nproc, max_restarts=1,
                                   restart_nproc=max(1, a.nproc // 2))
        for name, r in runs.items():
            out = os.path.join(d, name)
            cmd = [sys.executable, JOB, "--out", out, "--device", "cuda", "--steps", str(a.steps)] + r["extra"]
            att = L.launch(cmd, r["nproc"], nnodes=a.nnodes, node_rank=a.node_rank, master=a.master,
                           max_restarts=r.get("max_restarts", 0), restart_nproc=r.get("restart_nproc"), env=env)
            if a.node_rank:
                rep[name] = {"attempts": [{"nproc": x.nproc, "codes": x.codes} for x in att]}
                continue
            rep[name] = {"attempts": [{"nproc": x.nproc, "codes": x.codes, "failed_rank": x.failed_rank,
                                       "seconds": round(x.seconds, 1)} for x in att]}
            try:
                finals[name] = torch.load(os.path.join(out, "final.pt"), weights_only=False)
            except OSError:
                rep[name]["error"] = "no final state"
        base = finals.get("whole")
        for name in [n for n in ("restart", "elastic") if n in runs and a.node_rank == 0]:
            f = finals.get(name)
            if base is None or f is None:
                rep[name]["bitwise"] = False
                continue
            same = f["step"] == base["step"] and all(torch.equal(x, y) for x, y in zip(f["params"], base["params"])) \
                and all(torch.equal(x, y) for s in base["opt"] for x, y in zip(f["opt"][s], base["opt"][s]))
            rep[name]["bitwise"] = bool(same)
            rep[name]["world_at_end"] = f["world"]
    ok = a.node_rank != 0 or all(rep[n].get("bitwise") for n in ("restart", "elastic") if n in rep)
    rep["pass"] = ok
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep), flush=True)
    print("LAUNCH_GPU_CHECK", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
