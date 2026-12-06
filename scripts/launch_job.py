"""A data parallel training job for tests/test_launch.py and scripts/launch_gpu_check.py, started by ``truestar launch``: it joins from
the launcher's environment, resumes from the last complete replica checkpoint, saves one after every
step, and can crash on purpose. The global batch is fixed: with fewer ranks than ``--base-world`` each
rank accumulates more micro batches, so the step is bitwise the base world's step."""

import argparse
import json
import os
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--base-world", type=int, default=2)
    ap.add_argument("--rows", type=int, default=16, help="global batch rows")
    ap.add_argument("--shard", type=int, default=1)
    ap.add_argument("--crash-at", type=int, default=0, help="rank --crash-rank exits with 3 before saving this step, first attempt only")
    ap.add_argument("--crash-rank", type=int, default=1, help="the global rank that crashes (default 1)")
    ap.add_argument("--timeout", type=float, default=300.0, help="collective timeout in seconds (a rank whose peer died waits this long)")
    ap.add_argument("--slow-first", type=float, default=0.0,
                    help="rank --crash-rank sleeps this many seconds before its first step, first attempt only "
                         "(a cold compile or a slow load on one node)")
    ap.add_argument("--die-first", action="store_true",
                    help="rank --crash-rank exits with 3 before its first step, first attempt only")
    ap.add_argument("--hang-first", action="store_true",
                    help="rank --crash-rank hangs before its first step (its heartbeat thread goes on), first attempt only")
    ap.add_argument("--times", action="store_true", help="write times-<rank>.json: join end, first step start and end")
    ap.add_argument("--env-only", action="store_true")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"),
                    help="cuda: GPU LOCAL_RANK over NCCL, the compiled CUDA executor")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.env_only:
        keys = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "TRUESTAR_MASTER", "TRUESTAR_RESTART", "TRUESTAR_LOCAL_WORLD")
        with open(os.path.join(a.out, f"env-{os.environ['RANK']}.json"), "w") as f:
            json.dump({k: os.environ.get(k) for k in keys}, f)
        os._exit(0)

    import truestar
    from truestar import Tensor, nn, optim
    from truestar.parallel.devices import join_from_env, leave

    import time

    torch.set_num_threads(1)
    cuda = a.device == "cuda"
    t_begin = time.time()
    comm = join_from_env(device=a.device, backend="nccl" if cuda else "gloo", timeout=a.timeout)
    dev = torch.device(comm.device) if cuda else torch.device("cpu")
    rank, world = comm.rank, comm.world
    if a.base_world % world:
        raise SystemExit(f"world {world} does not divide the base world {a.base_world}")
    acc = a.base_world // world
    net = nn.Sequential(nn.Linear(8, 24), nn.GELU(), nn.Linear(24, 3))
    globals().update(Tensor=Tensor, nn=nn, net=net)

    @truestar.native
    def loss(p: net.spec, x: Tensor["B", 8], y: Tensor["B", "i64"]) -> Tensor[()]:
        return nn.cross_entropy(net(p, x), y)

    step = truestar.train_step(loss, optim.AdamW(lr=1e-2), clip=0.5, data_parallel=comm, accumulate=acc,
                               shard=a.shard, canonical_norm=True, bucket_bytes=256,
                               **({"executor": "cuda"} if cuda else {}))

    def to(t):
        return {k: to(v) for k, v in t.items()} if isinstance(t, dict) else t.to(dev)
    from truestar.parallel.launch import last_complete

    done = last_complete(os.path.join(a.out, "ck"))
    if done:
        ts = step.load_replicas(done, device=dev if cuda else None)
        start = int(os.path.basename(done))
    else:
        ts = step.init(to(net.init(seed=0)))
        if cuda:
            ts.opt = {k: to(v) for k, v in ts.opt.items()}
        start = 0
    restart = int(os.environ.get("TRUESTAR_RESTART", "0"))
    t_joined = time.time()
    if restart == 0 and rank == a.crash_rank:
        if a.die_first:
            os._exit(3)
        if a.hang_first:
            while True:
                time.sleep(3600)
        time.sleep(a.slow_first)
    times = {"begin": t_begin, "joined": t_joined}
    for k in range(start + 1, a.steps + 1):
        if k == start + 1:
            times["step_start"] = time.time()
        g = torch.Generator().manual_seed(1000 + k)
        x = torch.randn(a.rows, 8, generator=g)
        y = torch.randint(0, 3, (a.rows,), generator=g)
        ts, _ = step(ts, x.chunk(world)[rank].to(dev), y.chunk(world)[rank].to(dev))
        if a.crash_at == k and restart == 0 and rank == a.crash_rank:
            os._exit(3)
        # one folder per step; the resume reads the newest folder every replica finished (last_complete)
        step.save_replica(os.path.join(a.out, "ck", f"{k:04d}"), ts)
        if k == start + 1:
            times["step_end"] = time.time()
            if a.times:
                with open(os.path.join(a.out, f"times-{rank}-{restart}.json"), "w") as f:
                    json.dump(times, f)
    whole = step.gather_state(ts)

    def leaves(t):
        return [v for kk in sorted(t) for v in leaves(t[kk])] if isinstance(t, dict) else [t]
    if rank == 0:
        torch.save({"params": [t.cpu() for t in leaves(whole.params)],
                    "opt": {s: [t.cpu() for t in leaves(v)] for s, v in whole.opt.items()},
                    "step": int(whole.step), "world": world, "restart": restart},
                   os.path.join(a.out, "final.pt"))
    leave()
    sys.stdout.flush()
    os._exit(0)         # skip the interpreter teardown (a gloo thread can abort it, tests/test_multirank.py)


if __name__ == "__main__":
    main()
